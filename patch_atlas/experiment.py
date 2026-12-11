"""Train two matched MAEs and test what frozen features preserve."""

import base64
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from .data import SHAPES, SIDE, TEXTURES, all_views, pretrain_batch
from .model import TOKENS, MaskedAutoencoder, mask_positions, masked_mse, patchify, unpatchify


DEFAULT_SEED = 1729
DEFAULT_STEPS = 300
DEFAULT_KEEP = 6
MODELS = {
    "pixels": "Raw pixels",
    "random": "Random MAE encoder",
    "same": "Same-texture MAE",
    "paired": "Paired-texture MAE",
}


def fresh_model(seed: int) -> MaskedAutoencoder:
    torch.manual_seed(seed)
    return MaskedAutoencoder()


def train(seed: int, steps: int, batch_size: int, keep: int, checkpoint: Path) -> None:
    weights = {}
    losses = {}
    for variant in ("same", "paired"):
        model = fresh_model(seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0014, weight_decay=.02)
        rng = torch.Generator().manual_seed(seed + 100_000)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=.00012)
        loss_curve = []
        started = time.monotonic()
        for step in range(steps):
            first, second = pretrain_batch(batch_size, rng)
            source = patchify(first)
            target = source if variant == "same" else patchify(second)
            visible, hidden = mask_positions(batch_size, keep, rng)
            prediction = model(source, visible)
            loss = masked_mse(prediction, target, hidden)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            loss_curve.append(loss.item())
            if (step + 1) % 50 == 0 or step + 1 == steps:
                recent = loss_curve[-min(50, steps):]
                print(f"{MODELS[variant]} step {step + 1:>4}/{steps}, recent masked MSE {sum(recent)/len(recent):.4f}", flush=True)
        print(f"Trained {MODELS[variant]} in {time.monotonic()-started:.1f}s", flush=True)
        weights[variant] = model.state_dict()
        losses[variant] = loss_curve

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    staged = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
    torch.save({"config": {"seed": seed, "steps": steps, "batch_size": batch_size, "keep": keep},
                "weights": weights, "losses": losses}, staged)
    staged.replace(checkpoint)


def load(checkpoint: Path):
    stored = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = stored["config"]
    models = {key: fresh_model(config["seed"]).eval() for key in ("random", "same", "paired")}
    for key, state in stored["weights"].items():
        models[key].load_state_dict(state)
    return config, models, stored["losses"]


@torch.inference_mode()
def features(view_bank: torch.Tensor, model: MaskedAutoencoder | None, readout: str) -> torch.Tensor:
    images = view_bank.reshape(-1, SIDE, SIDE)
    if model is None:
        encoded = images.flatten(1)
    else:
        encoded = torch.cat([model.representation(patchify(batch), readout) for batch in images.split(128)])
    return encoded.reshape(*view_bank.shape[:2], -1).clone()


def probe_texture_indices(labels: torch.Tensor, design: str) -> torch.Tensor:
    if design == "confounded":
        return labels
    if design != "balanced":
        raise ValueError(f"Unknown probe texture design: {design}")
    selected = torch.empty_like(labels)
    for shape in range(len(SHAPES)):
        matching = labels == shape
        count = int(matching.sum())
        if count % len(TEXTURES):
            raise ValueError(f"Balanced probe needs a multiple of {len(TEXTURES)} examples per shape")
        selected[matching] = torch.arange(count, device=labels.device) % len(TEXTURES)
    return selected


def paired_predictions(training: torch.Tensor, labels: torch.Tensor, test: torch.Tensor,
                       texture_indices: torch.Tensor | None = None) -> torch.Tensor:
    """Fit multinomial logistic regression using one view per labeled geometry."""
    selected = labels if texture_indices is None else texture_indices
    labeled_views = training[torch.arange(len(labels)), selected]
    mean = labeled_views.mean(dim=0)
    deviation = labeled_views.std(dim=0, unbiased=False).clamp_min(.02)
    standardized = (labeled_views - mean) / deviation
    head = nn.Linear(labeled_views.shape[1], len(SHAPES))
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    optimizer = torch.optim.LBFGS(head.parameters(), lr=1.0, max_iter=55, line_search_fn="strong_wolfe")

    def objective() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.cross_entropy(head(standardized), labels) + .018 * head.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    with torch.no_grad():
        return head((test - mean) / deviation).argmax(dim=-1)


def split_metrics(prediction: torch.Tensor, labels: torch.Tensor, resamples: torch.Tensor) -> dict:
    canonical = F.one_hot(labels, len(TEXTURES)).bool()
    correct = prediction == labels[:, None]
    id_correct = correct[canonical]
    ood_correct = correct[~canonical].reshape(len(labels), -1)
    id_prediction = prediction[canonical][:, None]
    flips = (prediction != id_prediction)[~canonical].reshape(len(labels), -1)
    per_example_delta = ood_correct.float().mean(dim=1) - id_correct.float()
    bootstrap_deltas = per_example_delta[resamples].mean(dim=1)
    ood_count = int(ood_correct.sum())
    return {"id_correct": int(id_correct.sum()), "id_total": len(labels),
            "ood_correct": ood_count, "ood_total": ood_correct.numel(),
            "flip_count": int(flips.sum()), "flip_total": flips.numel(),
            "robust_count": int(correct.all(dim=1).sum()), "robust_total": len(labels),
            "shift_interval": torch.quantile(bootstrap_deltas, torch.tensor([.025, .975])).tolist(),
            "ood_correct_by_texture": (correct & ~canonical).sum(dim=0).tolist(),
            "ood_total_by_texture": (~canonical).sum(dim=0).tolist()}


def tile(image: torch.Tensor) -> str:
    pixels = (image.clamp(0, 1) * 255).round().to(torch.uint8).flatten().tolist()
    return base64.b64encode(bytes(pixels)).decode("ascii")


@torch.inference_mode()
def examples(views, labels, models, predictions, keep, seed):
    first_indices = torch.stack([(labels == index).nonzero()[0, 0] for index in range(len(SHAPES))])
    classes = labels[first_indices]
    shifted_styles = (classes + 1) % len(TEXTURES)
    originals = views[first_indices, classes]
    shifted = views[first_indices, shifted_styles]
    source = patchify(originals)
    rng = torch.Generator().manual_seed(seed + 400_000)
    visible, hidden = mask_positions(len(source), keep, rng)
    hidden_index = hidden[:, :, None].expand(-1, -1, source.shape[-1])
    masks = torch.zeros_like(source).scatter(1, hidden_index, 1.)
    reconstruction = {}
    for key in ("same", "paired"):
        completion = models[key](source, visible)
        reconstruction[key] = unpatchify(torch.where(masks.bool(), completion, source))
    hidden_images = unpatchify(masks)
    return [{"shape": SHAPES[index], "id_texture": TEXTURES[index], "ood_texture": TEXTURES[shifted_styles[index]],
             "input": tile(originals[index]), "shifted": tile(shifted[index]), "mask": tile(hidden_images[index]),
             "same": tile(reconstruction["same"][index]), "paired": tile(reconstruction["paired"][index]),
             "decisions": {key: [SHAPES[pred[first_indices[index], style]] for style in (index, shifted_styles[index])]
                           for key, pred in predictions.items()}}
            for index in range(len(SHAPES))]


def evaluate(checkpoint: Path, train_per_shape: int, test_per_shape: int, readout: str = "mean",
             probe_textures: str = "confounded") -> dict:
    config, models, losses = load(checkpoint)
    seed = config["seed"]
    training, labels = all_views(train_per_shape, seed + 200_000)
    texture_indices = probe_texture_indices(labels, probe_textures)
    heldout, truth = all_views(test_per_shape, seed + 300_000)
    rng = torch.Generator().manual_seed(seed + 500_000)
    resamples = torch.randint(len(truth), (600, len(truth)), generator=rng)
    predictions = {}
    results = {}
    for key in MODELS:
        model = models.get(key)
        pred = paired_predictions(features(training, model, readout), labels,
                                  features(heldout, model, readout), texture_indices)
        results[key] = split_metrics(pred, truth, resamples)
        predictions[key] = pred
    config = {**config, "train_per_shape": train_per_shape, "test_per_shape": test_per_shape, "readout": readout}
    if probe_textures == "balanced":
        config["probe_textures"] = probe_textures
    return {"config": config,
            "torch_version": str(torch.__version__), "parameters": sum(p.numel() for p in models["same"].parameters()),
            "labels": MODELS, "metrics": results,
            "loss_summary": {key: {"first_25": sum(series[:25]) / len(series[:25]),
                                    "last_25": sum(series[-25:]) / len(series[-25:])} for key, series in losses.items()},
            "examples": examples(heldout, truth, models, predictions, config["keep"], seed)}
