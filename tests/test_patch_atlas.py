import json
from pathlib import Path
import tempfile
import unittest

import torch

from patch_atlas.data import SIDE, all_views, geometry, pretrain_batch
from patch_atlas.experiment import evaluate, probe_texture_indices, split_metrics, train
from patch_atlas.model import MaskedAutoencoder, gather, mask_positions, masked_mse, patchify, unpatchify
from patch_atlas.report import write_report


class PatchAtlasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_patches_round_trip(self):
        images = torch.arange(2 * SIDE * SIDE).reshape(2, SIDE, SIDE)
        self.assertTrue(torch.equal(unpatchify(patchify(images)), images))

    def test_paired_views_keep_shape_pixels_identical(self):
        views, labels = all_views(2, 41)
        replay, replay_labels = all_views(2, 41)
        different, _ = all_views(2, 42)
        self.assertTrue(torch.equal(views, replay))
        self.assertTrue(torch.equal(labels, replay_labels))
        self.assertFalse(torch.equal(views, different))
        first = views[:, :1]
        foreground = geometry(labels, torch.Generator().manual_seed(41)).foreground[:, None]
        self.assertTrue(foreground.any())
        self.assertTrue(torch.equal(views[foreground.expand_as(views)], first.expand_as(views)[foreground.expand_as(views)]))
        self.assertTrue(((views - first).abs().sum(dim=(2, 3))[:, 1:] > 0).all())

    def test_hidden_tokens_cannot_influence_the_encoder(self):
        model = MaskedAutoencoder().eval()
        first, _ = pretrain_batch(3, torch.Generator().manual_seed(9))
        patches = patchify(first)
        visible, hidden = mask_positions(3, 6, torch.Generator().manual_seed(19))
        changed = patches.scatter(1, hidden[:, :, None].expand(-1, -1, patches.shape[-1]), 97.)
        with torch.inference_mode():
            self.assertTrue(torch.equal(model.encode(patches, visible), model.encode(changed, visible)))
            self.assertTrue(torch.equal(model(patches, visible), model(changed, visible)))

    def test_visible_errors_do_not_contribute_to_masked_loss(self):
        target = torch.zeros(2, 16, 36)
        visible, hidden = mask_positions(2, 6, torch.Generator().manual_seed(35))
        changed_visible = target.scatter(1, visible[:, :, None].expand(-1, -1, 36), 100.)
        self.assertEqual(masked_mse(changed_visible, target, hidden).item(), 0)
        prediction = torch.ones_like(target, requires_grad=True)
        masked_mse(prediction, target, hidden).backward()
        self.assertEqual(gather(prediction.grad, visible).abs().sum().item(), 0)
        self.assertGreater(gather(prediction.grad, hidden).abs().sum().item(), 0)

    def test_metrics_compare_paired_shape_across_textures(self):
        prediction = torch.tensor([[0, 1, 0, 1], [1, 1, 1, 2]])
        metrics = split_metrics(prediction, torch.tensor([0, 1]), torch.tensor([[0, 1], [1, 1], [0, 0]]))
        self.assertEqual((metrics["id_correct"], metrics["id_total"]), (2, 2))
        self.assertEqual((metrics["ood_correct"], metrics["ood_total"]), (3, 6))
        self.assertEqual((metrics["flip_count"], metrics["flip_total"]), (3, 6))
        self.assertEqual(metrics["robust_count"], 0)

    def test_spatial_representation_retains_patch_axis(self):
        model = MaskedAutoencoder().eval()
        tokens = torch.zeros(2, 16, 36)
        with torch.inference_mode():
            self.assertEqual(model.representation(tokens, "spatial").shape, (2, 16 * 40))
            self.assertEqual(model.representation(tokens, "mean").shape, (2, 40))

    def test_balanced_probe_uses_each_texture_equally_at_the_same_label_budget(self):
        labels = torch.arange(4).repeat_interleave(8)
        balanced = probe_texture_indices(labels, "balanced")
        self.assertEqual(balanced.shape, labels.shape)
        for shape in range(4):
            self.assertEqual(torch.bincount(balanced[labels == shape]).tolist(), [2, 2, 2, 2])
        self.assertTrue(torch.equal(probe_texture_indices(labels, "confounded"), labels))
        with self.assertRaises(ValueError):
            probe_texture_indices(labels[:-1], "balanced")

    def test_end_to_end_checkpoint_and_offline_report(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch)
            checkpoint = path / "small.pt"
            report = path / "demo.html"
            train(11, 2, 4, 6, checkpoint)
            results = evaluate(checkpoint, 3, 4)
            write_report(results, report)
            review = report.read_text(encoding="utf-8")
            embedded = review.split('id="report-data">', 1)[1].split("</script>", 1)[0]
            self.assertEqual(json.loads(embedded), results)
            self.assertEqual(len(results["examples"]), 4)
            self.assertEqual(set(results["metrics"]), {"pixels", "random", "same", "paired"})
            self.assertEqual(results["metrics"]["paired"]["ood_total"], 48)


if __name__ == "__main__":
    unittest.main()
