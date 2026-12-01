"""Predict yield density from raw YOLO plot-date counts."""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .data import HORIZONS, histories, prepare_counts
from .model import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evaluation", action="store_true", help="Use pre-holdout frozen models")
    args = parser.parse_args()
    frame = pd.read_csv(args.counts, dtype={"season": str})
    observations = pd.DataFrame(histories(prepare_counts(frame)))
    if observations.empty:
        raise ValueError("No valid YOLO observations")
    prefix = "evaluation" if args.evaluation else "latest"
    predictions = []
    for horizon in HORIZONS:
        bundle = joblib.load(args.models / f"{prefix}_h{horizon}.joblib")
        block = observations[["season", "plot", "origin_date", "history_count"]].copy()
        block["horizon_days"] = horizon
        block["forecast_date"] = block["origin_date"] + pd.Timedelta(days=horizon)
        block["prediction_g_m2"] = predict(bundle, observations)
        predictions.append(block)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(predictions, ignore_index=True).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
