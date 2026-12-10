"""Out-of-fold RMSE of an ensemble: average the val predictions of several experiments.

    python scripts/ensemble_oof.py models/resnet18_tta_repro models/resnet34_tta ...

Each experiment folder holds four *_val.csv (one per fold) with columns
image_id, usability, eval_ok, pred. This pools each experiment's four files,
aligns the experiments by image_id, averages their `pred`, and prints the
pooled out-of-fold RMSE (eval_ok rows) of every single model and of the mean.

With --weights it does a small non-negative weight search (hill climbing on
the simplex) to find the best convex combination, reported alongside the plain
mean. The weights are chosen on the OOF predictions, so treat the improvement
over the mean with caution; the plain mean is the honest number to compare.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import rmse


def pooled_oof(folder: str) -> pd.DataFrame:
    files = sorted(Path(folder).glob("*_val.csv"))
    if len(files) != 4:
        raise SystemExit(f"expected four *_val.csv in {folder}, found {len(files)}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[df["eval_ok"] == 1][["image_id", "usability", "pred"]]
    return df.rename(columns={"pred": folder}).set_index("image_id")


def main() -> int:
    ap = argparse.ArgumentParser(description="Out-of-fold RMSE of an ensemble of experiments")
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--weights", action="store_true", help="also search non-negative weights")
    a = ap.parse_args()

    tables = [pooled_oof(f) for f in a.folders]
    y = tables[0]["usability"]
    merged = pd.concat([t[[f]] for t, f in zip(tables, a.folders)], axis=1, join="inner")
    y = y.loc[merged.index]
    print(f"aligned on {len(merged)} photographs")
    for f in a.folders:
        print(f"  {rmse(y, merged[f]):.4f}  {f}")

    mean = merged.mean(axis=1)
    print(f"ENSEMBLE MEAN RMSE {rmse(y, mean):.4f}")

    if a.weights:
        X = merged.to_numpy()
        yv = y.to_numpy()
        n = X.shape[1]
        w = np.full(n, 1.0 / n)
        best = rmse(yv, X @ w)
        step = 0.05
        for _ in range(2000):
            improved = False
            for i in range(n):
                for j in range(n):
                    if i == j or w[j] < step:
                        continue
                    cand = w.copy()
                    cand[i] += step
                    cand[j] -= step
                    r = rmse(yv, X @ cand)
                    if r < best - 1e-6:
                        w, best, improved = cand, r, True
            if not improved:
                step /= 2
                if step < 1e-3:
                    break
        print(f"ENSEMBLE WEIGHTED RMSE {best:.4f}  weights " +
              ", ".join(f"{f.split('/')[-1]}={wi:.2f}" for f, wi in zip(a.folders, w)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
