"""Apply saved YOLO-only bundles to plot-date detection count CSVs."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .run_study import STAGES, features

BASE = Path(__file__).resolve().parent


def histories(frame):
    required = {"season", "date", "plot", *STAGES}
    missing = required - set(frame)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    data = frame.copy()
    data["season"] = data.season.astype(str)
    data["plot"] = data["plot"].astype(str).str.upper()
    data["date"] = pd.to_datetime(data.date)
    if data.duplicated(["season", "date", "plot"]).any():
        raise ValueError("Duplicate season/date/plot rows")
    if not data.season.isin(["2324", "2526"]).all():
        raise ValueError("Expected season 2324 or 2526 to apply the known plant-count scaling")
    values = data[list(STAGES)].apply(pd.to_numeric, errors="coerce")
    valid = values.notna().all(axis=1) & values.ge(0).all(axis=1)
    if "status" in data:
        valid &= data.status.eq("complete")
    data = data.loc[valid].copy()
    data[list(STAGES)] = values.loc[valid].mul(data.season.map({"2324": .5, "2526": 1.0}), axis=0)
    if "plant_count" in data:
        bad = data[data.season.eq("2526")].groupby("date").plant_count.median()
        bad_dates = set(bad[bad.gt(20)].index)
        data = data[~(data.season.eq("2526") & data.date.isin(bad_dates))]
    rows = []
    for (season, plot), group in data.sort_values("date").groupby(["season", "plot"]):
        group = group.sort_values("date")
        for i, row in enumerate(group.itertuples(index=False)):
            past = group.iloc[max(0, i-2):i+1][list(STAGES)].to_numpy(dtype=float)
            padded = np.pad(past, ((3-len(past), 0), (0, 0)), mode="edge")
            result = {"season": season, "plot": plot, "origin_date": row.date, "history_count": len(past)}
            for t in range(3):
                for j, code in enumerate(STAGES):
                    result[f"{code}_{t}"] = padded[t, j]
            rows.append(result)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=Path, required=True, help="CSV with season,date,plot,FL,G,W,P; optional status,plant_count")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    x = histories(pd.read_csv(args.counts, dtype={"season": str}))
    if x.empty:
        raise ValueError("No valid YOLO rows")
    outputs = []
    for horizon in (7, 14, 21):
        bundle = joblib.load(BASE / "artifacts/models" / f"selected_h{horizon}.joblib")
        if "constant" in bundle:
            pred = np.full(len(x), bundle["constant"])
        else:
            pred = bundle["estimator"].predict(features(x, bundle["representation"]))
            if bundle["target_scale"] == "log":
                pred = np.expm1(np.clip(pred, -10, 15))
            pred = np.maximum(0, pred)
        block = x[["season", "plot", "origin_date", "history_count"]].copy()
        block["horizon_days"] = horizon
        block["expected_harvest_date"] = block.origin_date + pd.Timedelta(days=horizon)
        block["prediction_g_10plants"] = pred
        block["model"] = bundle["model_name"]
        outputs.append(block)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(outputs, ignore_index=True).to_csv(args.out, index=False)
    print(args.out)


if __name__ == "__main__":
    main()
