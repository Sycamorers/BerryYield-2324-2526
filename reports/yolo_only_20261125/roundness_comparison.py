"""Paired YOLO versus YOLO-plus-roundness forecasting comparison."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from . import run_study as base

HERE = Path(__file__).resolve().parent
OUT = HERE / "roundness_comparison"
TRAITS = base.ROOT / "canopy_pipeline/final_results/gnv_canopy_traits_3years.csv"
INPUTS = ("YOLO", "YOLO + roundness")


def load_matched_samples():
    samples = pd.read_csv(base.OUT / "samples.csv", dtype={"season": str}, parse_dates=["origin_date", "target_date"])
    traits = pd.read_csv(TRAITS, dtype={"season": str}, parse_dates=["date"])
    traits["plot"] = traits["plot"].str.upper()
    traits = traits[traits.season.isin(base.SEASONS)]
    assert not traits.duplicated(["season", "date", "plot"]).any()
    lookup = traits.set_index(["season", "date", "plot"]).mean_roundness
    for i, row in samples.iterrows():
        dates = [pd.Timestamp(x) for x in row.history_dates.split("|")]
        past = [lookup.get((row.season, day, row["plot"]), np.nan) for day in dates]
        padded = [past[0]] * (3 - len(past)) + past
        for step, value in enumerate(padded):
            samples.at[i, f"roundness_{step}"] = value
    cols = [f"roundness_{i}" for i in range(3)]
    assert samples[cols].notna().all().all() and samples[cols].ge(0).all().all() and samples[cols].le(1).all().all()
    assert samples.sample_id.is_unique
    return samples


def feature_matrix(frame, representation, feature_set):
    x = base.features(frame, representation)
    if feature_set == "YOLO":
        return x
    current = frame[["roundness_2"]].to_numpy(dtype=float)
    if representation == "current":
        r = current
    elif representation == "history":
        r = frame[[f"roundness_{i}" for i in range(3)]].to_numpy(dtype=float)
    elif representation == "delta":
        first = frame[["roundness_0"]].to_numpy(dtype=float)
        r = np.column_stack((current, current - first))
    else:
        raise ValueError(representation)
    return np.column_stack((x, r))


def predict(name, spec, train, test, feature_set):
    estimator, representation, target_scale = spec
    if estimator is None:
        return base.predict(name, spec, train, test)
    y = train.yield_g_10plants.to_numpy(dtype=float)
    model = clone(estimator)
    model.fit(feature_matrix(train, representation, feature_set), np.log1p(y) if target_scale == "log" else y)
    p = model.predict(feature_matrix(test, representation, feature_set))
    if target_scale == "log":
        p = np.expm1(np.clip(p, -10, 15))
    return np.maximum(0, p)


def run_fits(samples):
    predictions, fit_audit = [], []
    specs = base.candidates()
    for horizon in base.HORIZONS:
        h = samples[samples.horizon_days.eq(horizon)]
        evaluations = []
        for season in base.SEASONS:
            part = h[h.season.eq(season)]
            for origin, test in part.groupby("origin_date", sort=True):
                train = part[part.target_date.lt(origin)]
                if train.target_date.nunique() < 2:
                    fit_audit.append({"scenario": f"forward_{season}", "horizon_days": horizon, "origin_date": origin,
                                      "status": "unavailable", "n_train": len(train), "n_test": len(test)})
                    continue
                evaluations.append((f"forward_{season}", origin, train, test))
        train, test = h[h.season.eq("2324")], h[h.season.eq("2526")]
        evaluations.append(("transfer_2324_to_2526", pd.NaT, train, test))
        for scenario, origin, train, test in evaluations:
            assert set(train.sample_id).isdisjoint(test.sample_id)
            if scenario.startswith("forward_"):
                assert train.target_date.max() < test.origin_date.min()
            else:
                assert set(train.season).isdisjoint(test.season)
            for feature_set in INPUTS:
                for name, spec in specs.items():
                    p = predict(name, spec, train, test, feature_set)
                    fit_audit.append({"scenario": scenario, "horizon_days": horizon, "origin_date": origin,
                                      "feature_set": feature_set, "model": name, "status": "fit", "n_train": len(train),
                                      "n_test": len(test), "n_train_target_dates": train.target_date.nunique(),
                                      "latest_training_target": train.target_date.max(), "first_test_origin": test.origin_date.min()})
                    for row, value in zip(test.itertuples(index=False), p):
                        predictions.append({"scenario": scenario, "horizon_days": horizon, "feature_set": feature_set,
                                            "model": name, "sample_id": row.sample_id, "season": row.season, "plot": row.plot,
                                            "origin_date": row.origin_date, "target_date": row.target_date,
                                            "observed_g_10plants": row.yield_g_10plants, "predicted_g_10plants": value})
    pred = pd.DataFrame(predictions)
    assert not pred.duplicated(["scenario", "horizon_days", "feature_set", "model", "sample_id"]).any()
    metrics = []
    for (scenario, horizon, fs, name), group in pred.groupby(["scenario", "horizon_days", "feature_set", "model"]):
        row = {"scenario": scenario, "horizon_days": horizon, "feature_set": fs, "model": name,
               "n": len(group), "target_dates": group.target_date.nunique(), "plots": group["plot"].nunique()}
        row.update(base.metric(group.observed_g_10plants.to_numpy(), group.predicted_g_10plants.to_numpy()))
        metrics.append(row)
    metrics = pd.DataFrame(metrics)
    # The pure-YOLO branch must reproduce the established experiment exactly.
    old = pd.read_csv(base.OUT / "predictions.csv")
    old = old.rename(columns={"predicted_g_10plants": "prior_prediction"})
    check = pred[pred.feature_set.eq("YOLO")].merge(old[["scenario", "horizon_days", "model", "sample_id", "prior_prediction"]],
                                                    on=["scenario", "horizon_days", "model", "sample_id"], validate="one_to_one")
    assert len(check) == len(pred) // 2
    max_diff = np.max(np.abs(check.predicted_g_10plants - check.prior_prediction))
    assert max_diff < 1e-8, max_diff
    return pred, metrics, pd.DataFrame(fit_audit), float(max_diff)


def paired_differences(predictions):
    a = predictions[predictions.feature_set.eq("YOLO")]
    b = predictions[predictions.feature_set.eq("YOLO + roundness")]
    paired = a.merge(b, on=["scenario", "horizon_days", "model", "sample_id"], suffixes=("_yolo", "_roundness"), validate="one_to_one")
    assert np.allclose(paired.observed_g_10plants_yolo, paired.observed_g_10plants_roundness)
    paired["absolute_error_yolo"] = np.abs(paired.predicted_g_10plants_yolo - paired.observed_g_10plants_yolo)
    paired["absolute_error_roundness"] = np.abs(paired.predicted_g_10plants_roundness - paired.observed_g_10plants_yolo)
    paired["error_delta_g"] = paired.absolute_error_roundness - paired.absolute_error_yolo
    rows = []
    rng = np.random.default_rng(20261125)
    for (scenario, horizon, model), part in paired.groupby(["scenario", "horizon_days", "model"]):
        clusters = [g.error_delta_g.to_numpy() for _, g in part.groupby("target_date_yolo")]
        draws = []
        for _ in range(2000):
            ids = rng.integers(0, len(clusters), size=len(clusters))
            draws.append(np.concatenate([clusters[i] for i in ids]).mean())
        rows.append({"scenario": scenario, "horizon_days": horizon, "model": model, "n": len(part),
                     "target_date_clusters": len(clusters), "MAE_yolo": part.absolute_error_yolo.mean(),
                     "MAE_yolo_roundness": part.absolute_error_roundness.mean(), "delta_roundness_minus_yolo_g": part.error_delta_g.mean(),
                     "bootstrap_95_low": np.quantile(draws, .025), "bootstrap_95_high": np.quantile(draws, .975)})
    return paired, pd.DataFrame(rows)


def selected_pairs(metrics):
    selections = []
    for h in base.HORIZONS:
        val = metrics[(metrics.scenario == "forward_2324") & metrics.horizon_days.eq(h)]
        if val.empty:
            selections.append({"horizon_days": h, "feature_set": "YOLO", "model": "Train median",
                               "selection_basis": "No chronological training-season validation; fixed median fallback"})
            continue
        base_mae = val[(val.feature_set == "YOLO") & (val.model == "Train median")].iloc[0].MAE_g_10plants
        choices = val[~val.model.isin(["Train mean", "Train median"])].sort_values(["MAE_g_10plants", "feature_set", "model"])
        winner = choices.iloc[0]
        if winner.MAE_g_10plants < base_mae:
            selections.append({"horizon_days": h, "feature_set": winner.feature_set, "model": winner.model,
                               "selection_basis": "Lowest training-season chronological MAE below median baseline"})
        else:
            selections.append({"horizon_days": h, "feature_set": "YOLO", "model": "Train median",
                               "selection_basis": "No candidate beat the median baseline in training-season validation"})
    return pd.DataFrame(selections)


def descriptive_roundness(samples):
    rows = []
    for (season, horizon), group in samples.groupby(["season", "horizon_days"]):
        x = group.roundness_2.to_numpy(dtype=float)
        y = group.yield_g_10plants.to_numpy(dtype=float)
        xc = group.roundness_2 - group.groupby("origin_date").roundness_2.transform("mean")
        yc = group.yield_g_10plants - group.groupby("origin_date").yield_g_10plants.transform("mean")
        rows.append({"season": season, "horizon_days": horizon, "n": len(group), "origin_dates": group.origin_date.nunique(),
                     "roundness_mean": x.mean(), "roundness_std": x.std(ddof=1), "raw_pearson_r": np.corrcoef(x, y)[0, 1],
                     "within_origin_date_pearson_r": np.corrcoef(xc, yc)[0, 1]})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    samples = load_matched_samples()
    predictions, metrics, fits, max_diff = run_fits(samples)
    paired, differences = paired_differences(predictions)
    selection = selected_pairs(metrics)
    descriptive = descriptive_roundness(samples)
    for name, frame in (("samples", samples), ("predictions", predictions), ("metrics", metrics),
                        ("fit_audit", fits), ("paired_predictions", paired), ("paired_mae", differences),
                        ("selection", selection), ("roundness_descriptive", descriptive)):
        frame.to_csv(OUT / f"{name}.csv", index=False)
    audit = {"scope": "same YOLO samples, target, scaling, horizons, models and fitting protocol as prior report",
             "comparison": list(INPUTS), "roundness_source": str(TRAITS.relative_to(base.ROOT)),
             "roundness_sha256": base.sha(TRAITS), "n_samples": len(samples), "missing_roundness": 0,
             "max_original_yolo_prediction_difference_g": max_diff,
             "selection_rule": "model and feature set selected on forward_2324 MAE only, if below YOLO median; 21d fixed fallback",
             "paired_bootstrap": "2000 resamples of target harvest dates; positive delta means roundness is worse"}
    (OUT / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(selection.to_string(index=False))
    print(differences[differences.scenario.eq("transfer_2324_to_2526")].sort_values(["horizon_days", "delta_roundness_minus_yolo_g"]).to_string(index=False))


if __name__ == "__main__":
    main()
