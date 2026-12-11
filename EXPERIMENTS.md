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
(trains four folds and prints the pooled out-of-fold RMSE).

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | the reference, own run | | `configs/reference.yaml` | 0.1728 | 0.1836 | 0.2334 | 0.1738 | 0.1946 | yes |
| 1 | `model.widths` [8,16,32,64]→[16,32,64,128] | more capacity to capture local defects | `configs/widths16.yaml` | 0.1629 | 0.1791 | 0.2294 | 0.1828 | 0.1933 | yes |
| 2 | pretrained ImageNet ResNet-18 @512 px (from SmallCNN) | an ImageNet backbone brings edge/texture features the tiny net learns from scratch; blur and defects are texture | `configs/resnet18.yaml` | 0.1299 | 0.1265 | 0.1579 | 0.1453 | 0.1439 | yes |
| 3 | + test-time augmentation: average each photo with its mirror | the mirror is label-safe; averaging two views smooths the estimate | `configs/resnet18_tta.yaml` | — | — | — | — | 0.1429 | yes |
| 4 | image size 512 → 768 px | the label is mostly fine blur, which survives better at higher resolution; worst errors are on the blurry low-usability tail | `configs/resnet18_768_tta.yaml` | 0.1311 | 0.1320 | 0.1663 | 0.1304 | 0.1423 | yes (tiny) |
| 5 | ConvNeXt-tiny @512 + TTA (backbone resnet18 → convnext_tiny) | a modern backbone (ImageNet 82.5 % vs 69.8 %) with a very different architecture; the single-model plateau was the backbone, not the pipeline | `configs/convnext_tiny_tta.yaml` | 0.1302 | 0.1238 | 0.1373 | 0.1163 | 0.1270 | yes |
| 6 | ensemble of ConvNeXt-tiny, two seeds (42, 123), mean of TTA predictions | ConvNeXt dominates the weaker ResNet/EfficientNet models, so a seed-ensemble of ConvNeXt averages strong decorrelated members instead of dragging a strong model down with weak ones | `configs/convnext_tiny_tta.yaml`, `configs/convnext_tiny_s123.yaml` | — | — | — | — | 0.1249 | yes |
| 7 | add ConvNeXt-tiny @768 px to the ensemble | a different resolution decorrelates more than a second seed; the two 512 px seeds are nearly identical (0.1270 / 0.1269) | + `configs/convnext_tiny_768.yaml` | | | | | running | ? |

**Why not the 5-model equal-weight ensemble.** With equal weights the mean of
all five models is 0.1292, *worse* than ConvNeXt alone (0.1270): the ResNet-18
(0.143), ResNet-34 (0.140) and EfficientNet-B0 (0.144) models are far weaker
and drag the average down. Adding any one of them to ConvNeXt raises the RMSE
to ~0.128. A weight search gives 0.1250 but puts 0.68 on ConvNeXt and is fit on
the OOF predictions, so it is not a trustworthy step. The honest way to beat a
single strong model is to ensemble *several strong* models — hence step 6.

**Notes.**
- The checkpoints committed earlier under `models/resnet18/` were produced by
  older, now-incompatible model code (their state dict does not load into the
  current `PretrainedCNN`). Steps 2–3 here are fresh runs of the current code,
  so every number reproduces from `main`.
- Step 3 fold numbers: TTA is a prediction-time change; its per-fold values
  are 0.1289 / 0.1257 / 0.1573 / 0.1444 (pooled 0.1429).
- Step 5 (ConvNeXt-tiny) is the single-model breakthrough: 0.1270, well below
  every ResNet/EfficientNet variant (0.140–0.144). The pipeline plateau around
  0.142 was the backbone.
- Step 6 (2-seed ensemble) reproduced with
  `python scripts/ensemble_oof.py models/convnext_tiny_tta models/convnext_tiny_s123`.
  Both seeds score ~0.127 alone; their mean is 0.1249.

**Selected submission:** TBD.
