# PatchAtlas

A small masked vision Transformer experiment that asks whether a classifier can still recognize a shape when its background changes. Two matched masked autoencoders learn from procedural images. Frozen probes then reveal which representations generalize beyond the texture shortcut available in the labeled examples.

![PatchAtlas report preview with model comparisons and five image tiles](docs/demo.png)

## Open the experiment

After cloning, open the [mean-pooling report](docs/index.html) or [spatial-token report](docs/spatial-report.html) in a browser. Their tables and image tiles come from the recorded training run. The shape buttons switch between four held-out examples and display the original image, a texture intervention, the visible encoder patches, both decoder completions, and the predicted labels.

To serve the report from the checkout, run the following command and visit [the local report](http://127.0.0.1:8061).

```bash
python -m http.server 8061 --bind 127.0.0.1 --directory docs
```

## Reproduce it on CPU

Use a Python version supported by your PyTorch CPU wheel. The checked-in run was recorded with Python 3.14 and PyTorch 2.14.1+cpu. Model training and reporting run offline after dependency installation. Data generation requires no downloads.

```bash
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python -m patch_atlas --threads 1 run
python -m unittest discover -s tests -v
```

The run writes a checkpoint, `runs/metrics.json`, and `runs/report.html`. Use `python -m patch_atlas --threads 1 train --steps 500` to produce another checkpoint and `python -m patch_atlas eval --train-per-shape 32` to vary the labeled budget.

The checked-in checkpoint contains the two trained 40,332-parameter models. To run the spatial readout ablation without retraining, use the following command. Checkpoints load as weights and basic data through PyTorch's `weights_only=True` mode.

```bash
python -m patch_atlas --threads 1 eval --checkpoint checkpoints/default.pt --readout spatial
```

## Experimental design

1. **Create paired views.** Generate 24×24 images containing a ring, diamond, cross, or pair of bars. Translation, rotation, shape size, brightness, texture phase, and texture scale vary. The four evaluation views for a geometry share foreground pixels exactly and differ in the background pattern.
2. **Pretrain two MAEs.** Divide the source image into sixteen 6×6 patches. Project and encode six visible patches through a two-block Transformer. A one-block decoder restores positional order with learned mask tokens. Optimize MSE on the ten hidden patches. The same-texture model reconstructs the original pixels. The paired-texture model reconstructs a second unlabeled view of the same shape with independently drawn background and noise. The models share initialization, minibatches, masks, and optimizer settings.
3. **Freeze the encoder.** Embed all sixteen patches in each complete image. The first probe uses their mean, and the spatial ablation concatenates the tokens in patch order. Fit the same standardized multinomial logistic probe for both MAEs and an untrained encoder with the same architecture. Apply the same probe procedure to flattened pixels as a spatial baseline. Only the probe sees shape labels.
4. **Measure the background shortcut.** The 64 labeled probe images pair each shape with one texture category. Evaluate 400 fresh geometries using the matching texture and all three off-diagonal textures. Paired measurements on the 1,200 shifted views reveal how often the prediction moves when only the background changes.

## Recorded results

| Representation | Shifted accuracy, mean readout | Shifted accuracy, spatial readout | Prediction flips, spatial readout |
| --- | ---: | ---: | ---: |
| Raw pixels | 821/1,200 (68.4%) | 821/1,200 (68.4%) | 287/1,200 (23.9%) |
| Random MAE encoder | 170/1,200 (14.2%) | 537/1,200 (44.8%) | 641/1,200 (53.4%) |
| Same-texture MAE | 136/1,200 (11.3%) | 556/1,200 (46.3%) | 616/1,200 (51.3%) |
| Paired-texture MAE | 233/1,200 (19.4%) | 689/1,200 (57.4%) | 446/1,200 (37.2%) |

Keeping patch positions gave the largest improvement for the trained models. Within the spatial readout, pairing backgrounds during pretraining added 11.1 percentage points of shifted accuracy over the same-texture objective. The raw-pixel probe still led on this fixture.

[Mean-readout metric data](docs/metrics.json) · [Spatial-readout metric data](docs/spatial-metrics.json)

Prediction flips measure disagreement with the prediction for the same shape under the seen texture. The strongest robustness metric requires the probe to classify all four textures correctly for a geometry. The JSON includes an empirical 95% bootstrap interval for the shifted-minus-seen accuracy gap, resampling complete geometries together.

## Balanced probe control

```bash
python -m patch_atlas --threads 1 eval --checkpoint checkpoints/default.pt --readout spatial --probe-textures balanced
```

The balanced control gives each shape equal representation across the four background categories, while keeping one labeled view per geometry. It uses the same 64 training geometries, held-out views, checkpoint, readout, and optimizer as the confounded probe. For each shape, four labeled examples use each background. The control requires a per-shape label budget divisible by four.

The canonical evaluation group still uses the original shape-to-texture mapping. Its complement measures accuracy on the other three textures, each of which appears in the balanced probe's training data. The report labels these groups accordingly. [Balanced control report](docs/balanced-report.html) · [Metric data](docs/balanced-metrics.json)

| Spatial representation | Confounded probe, other textures | Balanced probe, other textures |
| --- | ---: | ---: |
| Raw pixels | 821/1,200 (68.4%) | 826/1,200 (68.8%) |
| Random MAE encoder | 537/1,200 (44.8%) | 777/1,200 (64.8%) |
| Same-texture MAE | 556/1,200 (46.3%) | 789/1,200 (65.8%) |
| Paired-texture MAE | 689/1,200 (57.4%) | 775/1,200 (64.6%) |

The paired-objective advantage depended on the label assignment in this run. With balanced labels, both learned representations improved on the other-texture group, and the same-texture encoder led the paired encoder by 1.2 percentage points.

The experiment uses one training seed and four procedural foreground families. The pretraining simulator supplies paired views and deliberately isolates background. Results characterize this intervention and label budget on synthetic images.

## Research

- PatchAtlas implements the visible-only encoder and asymmetric masked reconstruction design introduced by He et al. [Masked Autoencoders Are Scalable Vision Learners](https://openaccess.thecvf.com/content/CVPR2022/papers/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper.pdf)
- The controlled texture intervention makes a shortcut measurable by preserving the target shape while changing a correlated input feature. [Shortcut Learning in Deep Neural Networks](https://arxiv.org/abs/2004.07780)
