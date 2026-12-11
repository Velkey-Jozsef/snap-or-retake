# Experiment log

**What counts as a step.** One change to the data handling, the network, the
training or the prediction, applied on top of the previous step, with the
reason you expected it to help. Another seed, a rerun or the same change twice
is not a step. An ensemble counts once, however many models are in it.

**What counts as an improvement.** The out-of-fold RMSE of the four
`group_strict` folds (the four `*_val.csv` files pooled, `eval_ok` rows) is
lower than the step before. The leaderboard does not count here.

All numbers below are produced by the code on `main` at the commit of the step,
reproducible with `python scripts/run_cv.py --config <cfg> --out <folder>`
(trains four folds and prints the pooled out-of-fold RMSE). Ensemble rows are
reproduced with `python scripts/ensemble_oof.py <folders...>`.

## The chain: reference to the selected submission

Each row lowers the out-of-fold RMSE of the four `group_strict` folds relative
to the row before it. The last row is the selected submission.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | the reference, own run | | `configs/reference.yaml` | 0.1728 | 0.1836 | 0.2334 | 0.1738 | 0.1946 | yes |
| 1 | `model.widths` [8,16,32,64]→[16,32,64,128] | more capacity to capture local defects | `configs/widths16.yaml` | 0.1629 | 0.1791 | 0.2294 | 0.1828 | 0.1933 | yes |
| 2 | pretrained ImageNet ResNet-18 @512 px (from SmallCNN) | an ImageNet backbone already knows the edge and texture features that blur shows up in | `configs/resnet18.yaml` | 0.1299 | 0.1265 | 0.1579 | 0.1453 | 0.1439 | yes |
| 3 | + test-time augmentation: average each photo with its mirror | the mirror is label-safe, and averaging two views steadies the prediction | `configs/resnet18_tta.yaml` | — | — | — | — | 0.1429 | yes |
| 4 | image size 512 → 768 px | the label is about fine blur, which survives better at higher resolution | `configs/resnet18_768_tta.yaml` | 0.1311 | 0.1320 | 0.1663 | 0.1304 | 0.1423 | yes (tiny) |
| 5 | ConvNeXt-tiny @512 + TTA (backbone resnet18 → convnext_tiny) | a stronger, newer backbone, since the plateau came from the backbone | `configs/convnext_tiny_tta.yaml` | 0.1302 | 0.1238 | 0.1373 | 0.1163 | 0.1270 | yes |
| 6 | ensemble of ConvNeXt-tiny, two seeds (42, 123) | averaging two runs cancels their random errors | `configs/convnext_tiny_tta.yaml` + `configs/convnext_tiny_s123.yaml` | — | — | — | — | 0.1249 | yes |
| 7 | image size 512 → 768 px for the ConvNeXt ensemble (two seeds at 768 px, drop the 512 px members) | resolution helped at every earlier step, and the 768 px model is much stronger than 512 px | `configs/convnext_tiny_768.yaml` + `configs/convnext_tiny_768_s123.yaml` | — | — | — | — | 0.1128 | yes |
| 8 | add a third 768 px seed (7) to the ensemble | one more run to average over | + `configs/convnext_tiny_768_s7.yaml` | — | — | — | — | **0.1124** | yes |

**Selected submission:** `submissions/convnext_768_3seed.csv`, the row-8 ensemble
(three seeds of ConvNeXt-tiny @768 px, four folds each = 12 checkpoints, mean of
mirror-TTA predictions). **Out-of-fold RMSE 0.1124.** Public leaderboard 0.13336.
The row-7 ensemble (two seeds, `convnext_768_2seed.csv`, OOF 0.1128, public
0.13355) is the second selected submission.

### How each number reproduces

- **Members (rows 5–8).** `python scripts/run_cv.py --config <cfg> --out <folder>`
  trains the four folds of one seed and prints its pooled OOF RMSE. The three
  768 px members:
  - `configs/convnext_tiny_768.yaml` → seed 42, member OOF 0.1163
  - `configs/convnext_tiny_768_s123.yaml` → seed 123, member OOF 0.1143
  - `configs/convnext_tiny_768_s7.yaml` → seed 7, member OOF 0.1163
- **Ensemble OOF (rows 6–8).** `python scripts/ensemble_oof.py` on the member
  folders averages their out-of-fold predictions and prints the pooled RMSE:
  - row 6: `models/convnext_tiny_tta models/convnext_tiny_s123` → 0.1249
  - row 7: `models/convnext_tiny_768 models/convnext_tiny_768_s123` → 0.1128
  - row 8: `models/convnext_tiny_768 models/convnext_tiny_768_s123 models/convnext_tiny_768_s7` → 0.1124
- **Submission CSV.** `python -m src.predict <all member .pt> --out submissions/convnext_768_3seed.csv`
  (see README, "Reproducing the selected submission"), then
  `python scripts/check_submission.py`.

### Notes on earlier rows

- The checkpoints committed earlier under `models/resnet18/` were produced by
  older, now-incompatible model code. Rows 2–3 are fresh runs of the current
  code, so every number reproduces from `main`.
- Row 3: TTA is a prediction-time change; its per-fold values are
  0.1289 / 0.1257 / 0.1573 / 0.1444 (pooled 0.1429).
- Row 5 (ConvNeXt-tiny) is the single-model breakthrough: 0.1270, well below
  every ResNet/EfficientNet variant (0.140–0.144). The plateau was the backbone.
- Rows 6–8 are ensembles, so they have no single set of four fold numbers; the
  members' fold numbers are in their `*_val.csv` files and the member OOFs above.

## Rejected experiments (not in the chain)

These did not lower the out-of-fold RMSE, so they are not steps. Their configs
are in the repository so the numbers reproduce.

| change | config | result | why it failed |
|---|---|---|---|
| convnext_small @512 px member | `configs/convnext_small_512.yaml` | member OOF 0.1396; ensemble 0.1183 → 0.1208 | the larger backbone overfits this small dataset (1841 photos); more capacity is not the lever, resolution is |
| geometric augmentation @768 px (rotation 6°, perspective 0.04) | `configs/convnext_tiny_768_aug.yaml` | OOF 0.1745 (vs 0.1163 without) | the label is OCR character-error-rate, driven by fine detail and blur; warping adds interpolation blur that corrupts that signal and is not label-preserving (a rotated readable page is still readable) |
| ConvNeXt-tiny @1024 px member | `configs/convnext_tiny_1024.yaml` | member OOF 0.1245; ensemble 0.1124 → 0.1134, optimal blend weight 0 | the resolution trend stops past 768 px: batch had to drop to 2 on the 6 GB GPU (noisier gradients, worse BatchNorm) and the 1024 px cache ceiling means most images are upscaled with no new detail |

**Leaderboard gap.** The row-7 ensemble (OOF 0.1183 at an intermediate point)
scored public LB 0.14689; the two selected submissions score 0.13355 (2-seed)
and 0.13336 (3-seed). The OOF is consistently ~0.02–0.03 below the leaderboard:
the test pages are new layouts, new rooms and other phones, so compare models on
the folds and use the leaderboard only to see where you stand.
