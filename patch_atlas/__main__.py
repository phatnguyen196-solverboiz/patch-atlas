import argparse
import json
from pathlib import Path

import torch

from .data import TEXTURES
from .experiment import DEFAULT_KEEP, DEFAULT_SEED, DEFAULT_STEPS, MODELS, evaluate, train
from .model import TOKENS


def integer(lo: int, hi: int):
    def validate(raw: str) -> int:
        value = int(raw)
        if not lo <= value <= hi:
            raise argparse.ArgumentTypeError(f"Expected a value from {lo} to {hi}.")
        return value
    return validate


def add_training(parser):
    parser.add_argument("--seed", type=integer(0, 1_000_000_000), default=DEFAULT_SEED)
    parser.add_argument("--steps", type=integer(1, 100_000), default=DEFAULT_STEPS)
    parser.add_argument("--batch-size", type=integer(2, 1024), default=64)
    parser.add_argument("--keep", type=integer(1, TOKENS - 1), default=DEFAULT_KEEP)


def add_evaluation(parser):
    parser.add_argument("--train-per-shape", type=integer(2, 2_000), default=16)
    parser.add_argument("--test-per-shape", type=integer(2, 2_000), default=100)
    parser.add_argument("--readout", choices=("mean", "spatial"), default="mean")
    parser.add_argument("--probe-textures", choices=("confounded", "balanced"), default="confounded",
                        help="choose the texture assignment for labeled probe examples")
    parser.add_argument("--json-out", type=Path, default=Path("runs/metrics.json"))
    parser.add_argument("--report", type=Path, default=Path("runs/report.html"))


def main():
    parser = argparse.ArgumentParser(description="Measure how masked visual features respond to background shifts.")
    parser.add_argument("--threads", type=integer(1, 8), default=2)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train matched same-texture and paired-texture MAEs.")
    evaluation = commands.add_parser("eval", help="Fit frozen linear probes and export results.")
    run = commands.add_parser("run", help="Train both models, evaluate the probes, and generate a report.")
    for command in (training, evaluation, run):
        command.add_argument("--checkpoint", type=Path, default=Path("runs/patch-atlas.pt"))
    for command in (training, run):
        add_training(command)
    for command in (evaluation, run):
        add_evaluation(command)
    args = parser.parse_args()
    if args.command in {"eval", "run"} and len({args.checkpoint.resolve(), args.json_out.resolve(), args.report.resolve()}) != 3:
        parser.error("Checkpoint, metrics, and report require distinct output paths.")
    if args.command in {"eval", "run"} and args.probe_textures == "balanced" and args.train_per_shape % len(TEXTURES):
        parser.error(f"Balanced probe requires --train-per-shape to be a multiple of {len(TEXTURES)}.")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)

    if args.command in {"train", "run"}:
        train(args.seed, args.steps, args.batch_size, args.keep, args.checkpoint)
        print(f"Saved checkpoint at {args.checkpoint}")
    if args.command in {"eval", "run"}:
        if not args.checkpoint.is_file():
            parser.error(f"Train a checkpoint first. Missing {args.checkpoint}.")
        from .report import write_report

        result = evaluate(args.checkpoint, args.train_per_shape, args.test_per_shape, args.readout, args.probe_textures)
        first, second = ("Canonical", "Other") if args.probe_textures == "balanced" else ("ID", "OOD")
        print(f"{'Representation':<25} {first:>9} {second:>9} {'Style flips':>12} {'All styles':>12}")
        for key, metric in result["metrics"].items():
            fractions = [f"{metric[name] / metric[total]:.1%}" for name, total in (
                ("id_correct", "id_total"), ("ood_correct", "ood_total"),
                ("flip_count", "flip_total"), ("robust_count", "robust_total"))]
            print(f"{MODELS[key]:<25} {fractions[0]:>8} {fractions[1]:>8} {fractions[2]:>12} {fractions[3]:>12}")
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        write_report(result, args.report)
        print(f"Saved metrics at {args.json_out}\nSaved report at {args.report}")


if __name__ == "__main__":
    main()
