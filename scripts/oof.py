"""The out-of-fold RMSE of a four-fold experiment: the one number to compare.

    python scripts/oof.py models/reference

Each fold run of src.train wrote a *_val.csv: its predictions for the
photographs it did not train on. This pools the four files into one table,
keeps the rows the competition scores (eval_ok == 1), and prints the RMSE of
each file and then the pooled, out-of-fold RMSE.

The pooled number is not the mean of the four fold RMSEs: the folds differ in
size, so the rows are pooled first and the RMSE taken once over all of them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.evaluate import rmse


def main() -> int:
    ap = argparse.ArgumentParser(description="Out-of-fold RMSE of a four-fold experiment")
    ap.add_argument("folder", help="experiment folder, e.g. models/reference")
    a = ap.parse_args()

    files = sorted(Path(a.folder).glob("*_val.csv"))
    if len(files) != 4:
        print(f"expected four *_val.csv in {a.folder}, found {len(files)}")
        return 1

    frames = []
    for f in files:
        df = pd.read_csv(f)
        df = df[df["eval_ok"] == 1]
        print(f"{f.name}: RMSE {rmse(df['usability'], df['pred']):.4f} on {len(df)}")
        frames.append(df)

    pooled = pd.concat(frames, ignore_index=True)
    print(f"out-of-fold RMSE {rmse(pooled['usability'], pooled['pred']):.4f} "
          f"on {len(pooled)} photographs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
