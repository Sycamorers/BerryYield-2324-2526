"""Compare with and without roundness under the current algorithm protocol."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .algorithm_comparison import METHODS, dated_folds, design, fit_predict, rank, validate_membership
from .benchmark import META, sequence


def with_roundness(frame):
    return np.concatenate((design(frame), sequence(frame, ("roundness",))), axis=2)


def forecast_fold(job):
    scenario, fit_id, train, test = job
    if train["target_date"].max() >= test["origin_date"].min():
        raise ValueError(f"Training labels reach test date in {fit_id}")
    base = test[META].assign(scenario=scenario, fit_id=fit_id)
    x = with_roundness(train)
    tx = with_roundness(test)
    y = train["yield_g_m2"].to_numpy()
    with threadpool_limits(limits=1):
        rows = [base.assign(model=name, prediction_g_m2=fit_predict(name, x, y, tx))
                for name in METHODS]
    output = pd.concat(rows, ignore_index=True)
    if not np.isfinite(output["prediction_g_m2"]).all():
        raise ValueError(f"Nonfinite roundness forecasts in {fit_id}")
    return output


def train(analysis, workers):
    dates = ["origin_date", "target_date"]
    full = pd.read_csv(analysis / "samples_yolo.csv.gz", dtype={"season": str}, parse_dates=dates)
    matched = pd.read_csv(analysis / "samples_matched_traits.csv.gz",
                          dtype={"season": str}, parse_dates=dates)
    full = full.set_index("sample_id").sort_index()
    check = matched.set_index("sample_id").sort_index()
    unchanged = ["yield_g_m2", "season", "plot", "horizon_days", *dates, "history_dates"]
    pd.testing.assert_frame_equal(full[unchanged], check[unchanged])
    np.testing.assert_allclose(design(full), design(check), rtol=0, atol=0)
    out = analysis / "algorithm_comparison"
    base = pd.read_csv(out / "all_predictions.csv.gz", dtype={"season": str})
    base = base[base["scenario"].isin(["validation", "late_2526"])]
    jobs = dated_folds(matched)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        augmented = pd.concat(list(pool.map(forecast_fold, jobs)), ignore_index=True)
    validate_membership(augmented)
    ids = ["scenario", "fit_id", "sample_id", "model"]
    paired = base.merge(augmented[ids + ["prediction_g_m2"]], on=ids, validate="one_to_one",
                        suffixes=("_without", "_with"))
    if len(paired) != len(base) or len(paired) != len(augmented):
        raise ValueError("Unequal roundness test sets")

    _, _, without, _ = rank(base)
    _, _, with_trait, _ = rank(augmented)
    metrics = ["validation_mae_g_m2", "test_mae_g_m2", "test_rmse_g_m2"]
    keys = ["model", "horizon_days"]
    rates = without[keys + metrics].merge(with_trait[keys + metrics], on=keys,
                                         suffixes=("_without", "_with"), validate="one_to_one")
    for metric in metrics:
        rates[f"{metric}_delta"] = rates[f"{metric}_with"] - rates[f"{metric}_without"]
    rates.to_csv(out / "roundness_comparison_by_lead.csv", index=False)
    overall = rates.drop(columns="horizon_days").groupby("model", as_index=False).mean()
    overall.to_csv(out / "roundness_comparison_overall.csv", index=False)
    paired.to_csv(out / "roundness_paired_predictions.csv.gz", index=False)
    print(overall[["model", "validation_mae_g_m2_delta", "test_mae_g_m2_delta"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    train(args.analysis, args.workers)


if __name__ == "__main__":
    main()
