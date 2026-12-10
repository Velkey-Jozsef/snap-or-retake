"""Train all four group_strict folds of one config and print the pooled out-of-fold RMSE.

    python scripts/run_cv.py --config configs/resnet18.yaml --out models/resnet18

One command per experiment: it runs `src.train --fold {0,1,2,3}` in turn, then
`scripts/oof.py` on the output folder. The pooled OOF RMSE (eval_ok rows) is
the number that decides whether a step improved, per EXPERIMENTS.md.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.evaluate import rmse


def main() -> int:
    ap = argparse.ArgumentParser(description="Train four folds and report out-of-fold RMSE")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--folds", default="0,1,2,3", help="comma-separated folds to (re)train; others reused")
    ap.add_argument("--skip-existing", action="store_true", help="skip folds whose *_val.csv already exists")
    a = ap.parse_args()

    folds = [f.strip() for f in a.folds.split(",") if f.strip()]
    for k in folds:
        existing = list(Path(a.out).glob(f"*_fold{k}_*_val.csv"))
        if a.skip_existing and existing:
            print(f"== fold {k}: reusing {existing[0].name}", flush=True)
            continue
        cmd = [sys.executable, "-m", "src.train", "--fold", k, "--config", a.config, "--out", a.out]
        if a.seed is not None:
            cmd += ["--seed", str(a.seed)]
        print(f"== fold {k}: {' '.join(cmd)}", flush=True)
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"fold {k} failed with code {r.returncode}")
            return r.returncode

    files = sorted(Path(a.out).glob("*_val.csv"))
    if len(files) != 4:
        print(f"expected four *_val.csv in {a.out}, found {len(files)}")
        return 1
    frames = []
    for f in files:
        df = pd.read_csv(f)
        df = df[df["eval_ok"] == 1]
        print(f"{f.name}: RMSE {rmse(df['usability'], df['pred']):.4f} on {len(df)}")
        frames.append(df)
    pooled = pd.concat(frames, ignore_index=True)
    print(f"OUT-OF-FOLD RMSE {rmse(pooled['usability'], pooled['pred']):.4f} on {len(pooled)} photographs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
