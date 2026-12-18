"""Score points with the final model, using only NumPy and pandas.

Usage:  python predict.py <input.csv> <output.csv>

The input needs the 13 feature columns listed in final_model.json (other columns are ignored and copied
through). Missing values are filled with the training median, as in training. The output adds:
  forest_probability      probability of natural forest
  plantation_probability  1 - forest_probability
  is_plantation           True when forest_probability is below the frozen cutoff (at most 5% of the
                          QC training forests were called plantation at this cutoff)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

MODEL = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "final_model.json")))


def forest_probability(df):
    f = MODEL["features"]
    X = df[[c["name"] for c in f]].to_numpy(float)
    X = np.where(np.isnan(X), [c["median_fill"] for c in f], X)
    z = (X - [c["mean"] for c in f]) / [c["sd"] for c in f]
    return 1 / (1 + np.exp(-(MODEL["intercept"] + z @ [c["coef_per_sd"] for c in f])))


if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    df = pd.read_csv(src, low_memory=False)
    df["forest_probability"] = forest_probability(df)
    df["plantation_probability"] = 1 - df["forest_probability"]
    df["is_plantation"] = df["forest_probability"] < MODEL["cutoff"]
    df.to_csv(dst, index=False)
    print(f"{len(df)} rows scored, {int(df.is_plantation.sum())} called plantation -> {dst}")
