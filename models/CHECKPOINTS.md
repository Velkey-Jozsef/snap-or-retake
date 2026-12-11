# Checkpoints behind the selected submissions

The two selected Kaggle submissions are ensembles of ConvNeXt-tiny @768 px folds:

- `convnext_768_2seed.csv` — seeds 42 + 123 (8 checkpoints), OOF 0.1128, public 0.13355
- `convnext_768_3seed.csv` — seeds 42 + 123 + 7 (12 checkpoints), OOF 0.1124, public 0.13336 (**selected best**)

The weight files are not in git (106 MB each, ~1.27 GB total; GitHub's per-file
limit is 100 MB). They are packaged as one zip on Google Drive:

- **Download:** https://drive.google.com/file/d/1gGvOBXSf7_AVkCAgmSW2xUb_sXTzRZ0Y/view?usp=sharing
- **File:** `checkpoints_768_3seed.zip`, 1,239,437,007 bytes (~1.18 GB)
- **SHA-256:** `a463830c3275b7c2f08bae9b3475819451ea35a7aaef9cee572b199662f50184`

Unzip into the repository root. They can also be regenerated exactly from the
configs in this repository — training is deterministic given the seed in each config:

```bash
python scripts/run_cv.py --config configs/convnext_tiny_768.yaml      --out models/convnext_tiny_768
python scripts/run_cv.py --config configs/convnext_tiny_768_s123.yaml --out models/convnext_tiny_768_s123
python scripts/run_cv.py --config configs/convnext_tiny_768_s7.yaml   --out models/convnext_tiny_768_s7
```

Each file is a `torch.save` dict with keys `config`, `state_dict`, `fold`
(see `src/model.py::load_checkpoint`). Sizes and SHA-256 of the exact files
behind the submissions:

| SHA-256 | path | bytes |
|---|---|---|
| `38dc9177422b8e9160e244e4859c2d639ee5e6946f12135712cb8e6b759dfb7a` | models/convnext_tiny_768/convnext_tiny_768_fold0_seed42.pt | 111350652 |
| `ca7a0ed44f9334c02c5edf1950f31c7b98004a89e02d3f0133e0c6126311448f` | models/convnext_tiny_768/convnext_tiny_768_fold1_seed42.pt | 111350652 |
| `a71e89300d6cb216134048c6adc4cd77cb62002a5c57d2d5c74570bd2c43d6b5` | models/convnext_tiny_768/convnext_tiny_768_fold2_seed42.pt | 111350652 |
| `7e953d2f2a2e2fdcaf0e0693613ee1760d3b757a9fc9cca30457d97ddc8829c9` | models/convnext_tiny_768/convnext_tiny_768_fold3_seed42.pt | 111350652 |
| `b078f350a9b2d6fbef8003685cb8e64b7789713a6340ce22d25a20f7b28f628b` | models/convnext_tiny_768_s123/convnext_tiny_768_fold0_seed123.pt | 111350838 |
| `04986e8c74009bf3593b602ce7175bfdff8fde27d9ea913c4c18b53d7f080025` | models/convnext_tiny_768_s123/convnext_tiny_768_fold1_seed123.pt | 111350838 |
| `2593640d86d27d769242fe7586218971dc84ed44b364718de97ec77f0f2810d7` | models/convnext_tiny_768_s123/convnext_tiny_768_fold2_seed123.pt | 111350838 |
| `f7a0fc8ccb61e31eb0c5904b0d6fefb5a31cac2499bf0756ba4e093f9aae8335` | models/convnext_tiny_768_s123/convnext_tiny_768_fold3_seed123.pt | 111350838 |
| `d5509b72539859bf2b2a20bbe1afd4fb6ac5b378dd9349ae1e8f384cb932eddd` | models/convnext_tiny_768_s7/convnext_tiny_768_fold0_seed7.pt | 111350466 |
| `e7e0b57b2237d9f554bcfdb3f966b1f7feba1b802028fae2f2a58a9a28ad78b5` | models/convnext_tiny_768_s7/convnext_tiny_768_fold1_seed7.pt | 111350466 |
| `0060684737c98e6e8b4781c10fe56c63de38bafc066d5a08d7558d54262ef665` | models/convnext_tiny_768_s7/convnext_tiny_768_fold2_seed7.pt | 111350466 |
| `122805626f40d297807c24e225736fa0998a2389aeba2d1a523cd7cefc922555` | models/convnext_tiny_768_s7/convnext_tiny_768_fold3_seed7.pt | 111350466 |

The 2-seed submission uses the first eight files; the 3-seed submission uses all twelve.
