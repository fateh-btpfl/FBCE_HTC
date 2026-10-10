#!/usr/bin/env python3
"""Predict the local flow boiling heat transfer coefficient from a CSV.

    python3 predict.py example/example_input.csv -o out.csv

The input CSV needs one row per operating point and the columns listed by
`python3 predict.py --columns`. Output adds Nu, h and in_range.
"""
import argparse
import sys

import pandas as pd

from fbce_htc import REQUIRED, predict


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", help="CSV of operating points")
    ap.add_argument("-o", "--output", help="where to write the result (default: stdout)")
    ap.add_argument("--columns", action="store_true", help="list the required columns and exit")
    a = ap.parse_args()

    if a.columns:
        for k, v in REQUIRED.items():
            print(f"{k:8s} {v}")
        return 0
    if not a.input:
        ap.error("give an input CSV, or --columns")

    d = pd.read_csv(a.input)
    out = pd.concat([d, predict(d)], axis=1)
    if a.output:
        out.to_csv(a.output, index=False)
        n = int((~out.in_range).sum())
        print(f"wrote {a.output}: {len(out)} prediction(s)"
              + (f", {n} outside the fitted envelope" if n else ""))
    else:
        out.to_csv(sys.stdout, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
