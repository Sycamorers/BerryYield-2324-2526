"""Estimate paired roundness effects with target-date clustered resampling."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .benchmark import BASELINES, KEYS


def compare(analysis):
    columns = KEYS + ["sample_id", "target_date", "yield_g_m2", "prediction_g_m2"]
    data = pd.read_csv(analysis / "predictions.csv.gz", usecols=columns)
    features = ("YOLO", "YOLO + roundness")
    primary = data[data["dataset"].eq("Matched traits") & data["feature_set"].isin(features)
                   & ~data["scenario"].str.startswith("phase_") & ~data["model"].isin(BASELINES)]
    key = ["scenario", "horizon_days", "model", "sample_id", "target_date", "yield_g_m2"]
    paired = primary.pivot(index=key, columns="feature_set", values="prediction_g_m2").reset_index()
    if paired[list(features)].isna().any().any():
        raise ValueError("Unequal YOLO and YOLO + roundness test membership")
    for f in features:
        paired[f] = (paired[f] - paired["yield_g_m2"]).abs()
    paired["delta"] = paired[features[1]] - paired[features[0]]
    groups = ["scenario", "horizon_days", "model"]
    rng = np.random.default_rng(20261202)
    rows = []
    for names, part in paired.groupby(groups):
        blocks = part.groupby("target_date")["delta"].agg(["sum", "count"]).to_numpy()
        low, high = np.nan, np.nan
        if len(blocks) >= 2:
            resampled = blocks[rng.integers(len(blocks), size=(2000, len(blocks)))].sum(axis=1)
            low, high = np.quantile(resampled[:, 0] / resampled[:, 1], [.025, .975])
        rows.append(dict(zip(groups, names)) | {
            "pairs": len(part), "harvest_dates": len(blocks), "yolo_mae_g_m2": part["YOLO"].mean(),
            "roundness_mae_g_m2": part["YOLO + roundness"].mean(),
            "delta_mae_g_m2": part["delta"].mean(), "interval_low": low, "interval_high": high,
        })
    pd.DataFrame(rows).to_csv(analysis / "roundness_paired_intervals.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    compare(parser.parse_args().analysis)


if __name__ == "__main__":
    main()
