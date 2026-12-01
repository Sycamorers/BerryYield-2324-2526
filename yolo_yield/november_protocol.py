"""Reproduce the November 25 count-only and roundness protocols in g/m²."""

import argparse
from pathlib import Path

from .benchmark import HORIZONS, KEYS, META, bootstrap, labeled, phase_dates, score
from .data import ROOT, STAGES, load_sources, prepare_counts

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

FEATURE_SETS = ("YOLO", "YOLO + roundness")
MEDIAN = "Train median"


def specifications():
    forest = RandomForestRegressor(n_estimators=160, min_samples_leaf=5,
                                  max_features=.8, random_state=42, n_jobs=1)
    return {
        MEDIAN: (None, "current", False), "Train mean": (None, "current", False),
        "Ridge current": (make_pipeline(StandardScaler(), Ridge(alpha=10)), "current", False),
        "Ridge history": (make_pipeline(StandardScaler(), Ridge(alpha=30)), "history", False),
        "Ridge delta": (make_pipeline(StandardScaler(), Ridge(alpha=20)), "delta", False),
        "Ridge log target": (make_pipeline(StandardScaler(), Ridge(alpha=20)), "current", True),
        "Huber current": (make_pipeline(StandardScaler(), HuberRegressor(epsilon=1.35, alpha=10,
                                                                        max_iter=500)), "current", False),
        "RF current": (forest, "current", False), "RF history": (forest, "history", False),
        "ExtraTrees current": (ExtraTreesRegressor(n_estimators=160, min_samples_leaf=5,
                                max_features=.8, random_state=42, n_jobs=1), "current", False),
        "HGB current": (HistGradientBoostingRegressor(max_iter=100, learning_rate=.05,
                                   max_leaf_nodes=7, min_samples_leaf=15, l2_regularization=10,
                                   random_state=42), "current", False),
    }


def design(data, representation, feature_set, red):
    stages = STAGES if red else STAGES[:-1]
    features = [*stages, "roundness"] if feature_set == "YOLO + roundness" else list(stages)
    history = np.stack([data[[f"{c}_{i}" for c in features]].to_numpy()
                        for i in range(3)], axis=1)
    history[:, :, :len(stages)] = np.log1p(history[:, :, :len(stages)])
    if representation == "history":
        return history.reshape(len(history), -1)
    if representation == "delta":
        return np.column_stack([history[:, -1], history[:, -1] - history[:, 0]])
    return history[:, -1, :]


def forecast(name, spec, train, test, feature_set, red=False):
    model, design_name, log_target = spec
    y = train["yield_g_m2"].to_numpy()
    if model is None:
        return np.full(len(test), np.median(y) if name == MEDIAN else y.mean())
    x, tx = (design(frame, design_name, feature_set, red) for frame in (train, test))
    fitted = clone(model).fit(x, np.log1p(y) if log_target else y)
    p = fitted.predict(tx)
    if log_target:
        p = np.expm1(np.clip(p, -10, 15))
    return p.clip(min=0)


def folds(data):
    for h in HORIZONS:
        part = data[data["horizon_days"].eq(h)]
        sources = {s: part[part["season"].eq(s)] for s in ("2324", "2526")}
        yield "2324_to_2526", sources["2324"], sources["2526"]
        for season, local in sources.items():
            for origin, test in local.groupby("origin_date"):
                train = local[local["target_date"].lt(origin)]
                if train["target_date"].nunique() >= 2:
                    yield f"within_{season}", train, test


def benchmark(data, name, feature_sets):
    rows = []
    specs = specifications()
    for scenario, train, test in folds(data):
        for features in feature_sets:
            for model, spec in specs.items():
                p = forecast(model, spec, train, test, features)
                rows.append(test[META].assign(dataset=name, scenario=scenario,
                    feature_set=features, model=model, prediction_g_m2=p))
    return pd.concat(rows, ignore_index=True)


def read_samples(path):
    return pd.read_csv(path, dtype={"season": str}, parse_dates=["origin_date", "target_date"])


def run(analysis, root):
    counts = read_samples(analysis / "samples_yolo.csv.gz")
    traits = read_samples(analysis / "samples_matched_traits.csv.gz")
    with threadpool_limits(limits=1):
        results = pd.concat([benchmark(counts, "YOLO available", FEATURE_SETS[:1]),
                             benchmark(traits, "Matched traits", FEATURE_SETS)])
        metrics = score(results, KEYS)
        output = analysis / "november_protocol"
        output.mkdir(exist_ok=True)
        results.to_csv(output / "predictions.csv.gz", index=False)
        metrics.to_csv(output / "metrics.csv", index=False)
        bootstrap(results).to_csv(output / "bootstrap_vs_median.csv", index=False)
        primary = metrics[metrics["dataset"].eq("YOLO available")]
        chosen = []
        for h in HORIZONS:
            validation = primary[primary["horizon_days"].eq(h) & primary["scenario"].eq("within_2324")]
            model, note = MEDIAN, "No eligible chronological 2324 validation"
            if len(validation):
                median = validation.loc[validation["model"].eq(MEDIAN), "mae_g_m2"].iloc[0]
                learned = validation[~validation["model"].isin([MEDIAN, "Train mean"])]
                best = learned.loc[learned["mae_g_m2"].idxmin()]
                if best["mae_g_m2"] < median:
                    model, note = best["model"], "Lowest learned 2324 validation MAE"
                else:
                    note = "Median beats learned candidates on 2324 validation"
            transfer = primary[primary["horizon_days"].eq(h) & primary["scenario"].eq("2324_to_2526")]
            selected = transfer[transfer["model"].eq(model)].iloc[0].to_dict()
            selected["median_transfer_mae_g_m2"] = transfer.loc[
                transfer["model"].eq(MEDIAN), "mae_g_m2"].iloc[0]
            selected["selection_reason"] = note
            chosen.append(selected)
        pd.DataFrame(chosen).to_csv(output / "cold_start_selection.csv", index=False)

        raw, yields, _, _ = load_sources(root)
        scans = prepare_counts(raw)
        excluded = scans["qc"].eq("excluded_duplicate_tracks") & scans[list(STAGES)].notna().all(axis=1)
        scans.loc[excluded, "qc"] = "valid"
        expanded = labeled(scans, yields, phase_dates(yields))
        sensitivity = []
        for h in HORIZONS:
            train = counts[counts["horizon_days"].eq(h) & counts["season"].eq("2324")]
            for label, data, red in (("Primary QC", counts, False),
                                     ("Reinclude February 23", expanded, False),
                                     ("Current ridge + red", counts, True)):
                test = data[data["horizon_days"].eq(h) & data["season"].eq("2526")]
                model_names = ("Ridge current",) if red else (
                    MEDIAN, "Ridge current", "Ridge history", "RF history", "ExtraTrees current"
                )
                for model in model_names:
                    p = forecast(model, specifications()[model], train, test, "YOLO", red=red)
                    sensitivity.append(test[META].assign(model=model, variant=label, prediction_g_m2=p))
        score(pd.concat(sensitivity), ["variant","model","horizon_days"]).to_csv(
            output / "sensitivity.csv", index=False)
    print(pd.DataFrame(chosen)[["horizon_days", "model", "mae_g_m2",
                                "median_transfer_mae_g_m2", "selection_reason"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--source-root", default=ROOT, type=Path)
    args = parser.parse_args()
    run(args.analysis, args.source_root.resolve())


if __name__ == "__main__":
    main()
