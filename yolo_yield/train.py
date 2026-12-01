"""Train and evaluate 7-, 14-, and 21-day YOLO-only strawberry yield forecasts."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .data import AREA_M2, HORIZONS, ROOT, forecast_samples, load_sources, prepare_counts
from .model import candidates, fit, predict, weighted_median

HOLDOUT_START = pd.Timestamp("2026-02-09")
WEIGHTS = (1.0, 0.25, 0.0)
BASELINE = "Training median"


def error_metrics(observed, predicted):
    return {
        "mae_g_m2": mean_absolute_error(observed, predicted),
        "rmse_g_m2": np.sqrt(mean_squared_error(observed, predicted)),
        "bias_g_m2": float(np.mean(predicted - observed)),
        "r2": r2_score(observed, predicted),
    }


def search(samples):
    """Rank candidates using only pre-holdout, walk-forward 2526 predictions."""
    development = samples[samples["target_date"].lt(HOLDOUT_START)]
    valid = development[development["season"].eq("2526")]
    horizon = int(samples["horizon_days"].iloc[0])
    specs = candidates()
    rows, folds = [], []
    for origin, test in valid.groupby("origin_date"):
        train = development[development["target_date"].lt(origin)]
        if train.empty:
            continue
        counts = train["season"].value_counts()
        folds.append({
            "origin_date": origin, "latest_training_harvest": train["target_date"].max(),
            "validation_harvests": "|".join(d.date().isoformat() for d in sorted(test["target_date"].unique())),
            "n_validation": len(test), "n_available_2324": counts.get("2324", 0),
            "n_available_2526": counts.get("2526", 0),
        })
        observed = test["yield_g_m2"]
        for weight in WEIGHTS:
            baseline = weighted_median(train, weight)
            rows.append({
                "candidate": BASELINE, "old_season_weight": weight, "origin_date": origin,
                "mae_g_m2": mean_absolute_error(observed, np.full(len(test), baseline)),
            })
            for spec in specs:
                predictions = predict(fit(spec, train, weight, horizon), test)
                rows.append({
                    "candidate": spec.name, "old_season_weight": weight, "origin_date": origin,
                    "mae_g_m2": mean_absolute_error(observed, predictions),
                })
    if len(folds) < 2:
        raise ValueError(f"At least two validation origins are required for horizon {horizon}")
    by_origin = pd.DataFrame(rows)
    ranking = (by_origin.groupby(["candidate", "old_season_weight"], as_index=False)
               .agg(validation_mae_g_m2=("mae_g_m2", "mean"), validation_origins=("origin_date", "size"))
               .sort_values(["validation_mae_g_m2", "candidate", "old_season_weight"],
                            ascending=[True, True, False]))
    selected = ranking[ranking["candidate"].ne(BASELINE)].iloc[0]
    baseline = ranking[ranking["candidate"].eq(BASELINE)].iloc[0]
    spec = next(spec for spec in specs if spec.name == selected["candidate"])
    return spec, selected, baseline, ranking, by_origin, pd.DataFrame(folds)


def write_horizon(samples, models):
    horizon = int(samples["horizon_days"].iloc[0])
    spec, selected, baseline, ranking, by_origin, folds = search(samples)
    train = samples[samples["target_date"].lt(HOLDOUT_START)]
    test = samples[(samples["season"].eq("2526")) & samples["origin_date"].ge(HOLDOUT_START)]
    if test.empty or set(train["target_date"]).intersection(test["target_date"]):
        raise ValueError(f"Invalid held-out harvests for horizon {horizon}")
    weight = float(selected["old_season_weight"])
    frozen = fit(spec, train, weight, horizon)
    latest = fit(spec, samples, weight, horizon)
    p = predict(frozen, test)
    for name, bundle in (("evaluation", frozen), ("latest", latest)):
        path = models / f"{name}_h{horizon}.joblib"
        joblib.dump(bundle, path, compress=3)
        np.testing.assert_allclose(predict(joblib.load(path), test), predict(bundle, test),
                                   rtol=0, atol=1e-10)
    out = test[["sample_id", "season", "plot", "origin_date", "target_date", "horizon_days",
                "actual_lead_days", "yield_g_m2"]].copy()
    out["prediction_g_m2"] = p
    out["median_baseline_g_m2"] = weighted_median(train, float(baseline["old_season_weight"]))
    result = {
        "horizon_days": horizon,
        **selected.to_dict(),
        "baseline_old_season_weight": float(baseline["old_season_weight"]),
        "baseline_validation_mae_g_m2": float(baseline["validation_mae_g_m2"]),
        "holdout_n": len(test), "holdout_origins": test["origin_date"].nunique(),
        "holdout_harvest_dates": test["target_date"].nunique(),
        "evaluation_n_2324": int(frozen["training_counts"].get("2324", 0)),
        "evaluation_n_2526": int(frozen["training_counts"].get("2526", 0)),
        "evaluation_latest_harvest": frozen["latest_training_harvest"],
        "latest_n_2324": int(latest["training_counts"].get("2324", 0)),
        "latest_n_2526": int(latest["training_counts"].get("2526", 0)),
        "latest_training_harvest": latest["latest_training_harvest"],
        **error_metrics(out["yield_g_m2"], out["prediction_g_m2"]),
        **{f"baseline_{k}": v for k, v in
           error_metrics(out["yield_g_m2"], out["median_baseline_g_m2"]).items()},
    }
    return result, out, *(frame.assign(horizon_days=horizon) for frame in (ranking, by_origin, folds))


def run(root, output):
    raw, harvests, workbook_qc, sources = load_sources(root)
    counts = prepare_counts(raw)
    samples = forecast_samples(counts, harvests)
    models = output / "models"
    models.mkdir(parents=True, exist_ok=True)
    results = [write_horizon(samples[samples["horizon_days"].eq(h)], models) for h in HORIZONS]
    metrics = pd.DataFrame([r[0] for r in results])
    predictions = pd.concat([r[1] for r in results], ignore_index=True)
    date_qc = (counts.groupby(["season", "date", "qc"]).size().rename("n_plots").reset_index()
               .merge(counts.groupby(["season", "date"], as_index=False)["plant_count"].median(),
                      on=["season", "date"], validate="many_to_one"))
    tables = {
        "yolo_observations": counts,
        "harvest_yields": harvests.sort_values(["season", "date", "plot"]),
        "date_qc": date_qc, "workbook_qc": workbook_qc, "forecast_samples": samples,
        "metrics": metrics, "holdout_predictions": predictions,
        "validation_rankings": pd.concat([r[2] for r in results], ignore_index=True),
        "validation_scores_by_origin": pd.concat([r[3] for r in results], ignore_index=True),
        "validation_folds": pd.concat([r[4] for r in results], ignore_index=True),
    }
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    audit = {
        "output_unit": "g/m^2 per observed harvest", "reference_area_m2": AREA_M2,
        "reference_basis": "2526 shorthand reference 1 m^2; 2324 area twice 2526",
        "holdout_start": HOLDOUT_START.date().isoformat(),
        "training_time_rule": "training harvest date strictly before forecast origin; evaluation fit frozen before first held-out origin",
        "selection": "minimum mean validation origin MAE among count-based candidates; median baseline independently selected",
        "holdout": "2526 origins on or after 2026-02-09; labels from future recorded harvests only",
        "matching": "nearest harvest within +/-2 days of requested lead; earlier date breaks ties",
        "software": {"numpy": np.__version__, "pandas": pd.__version__,
                     "scikit_learn": sklearn.__version__, "joblib": joblib.__version__},
        "source_sha256": {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sources},
    }
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.source_root.resolve(), args.out).to_string(index=False))


if __name__ == "__main__":
    main()
