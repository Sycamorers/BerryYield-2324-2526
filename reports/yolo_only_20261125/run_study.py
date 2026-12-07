"""Reproducible YOLO-only, ten-plant-equivalent yield forecasting study."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/berry_yolo_report_mpl")

import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from canopy_temporal_benchmark.load_2526_workbook import load_workbook_yields

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "artifacts"
STAGES = ("FL", "G", "W", "P")
SEASONS = ("2324", "2526")
HORIZONS = (7, 14, 21)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_sources():
    rows, labels, sources = [], [], []
    for path in sorted((ROOT / "data/real_data/2324_GNV_processed").glob("*/consolidated_summary_with_yield.csv")):
        frame = pd.read_csv(path, index_col=0)
        date = pd.to_datetime(path.parent.name, format="%y%m%d")
        sources.append(path)
        for plot in frame.columns:
            data = {"season": "2324", "date": date, "plot": plot.upper(), "source": str(path.relative_to(ROOT)), "status": "complete", "plant_tracks": np.nan}
            for code, name in zip((*STAGES, "R"), ("flower", "green", "white", "pink", "red")):
                data[code + "_raw"] = pd.to_numeric(frame.loc["strawberry_" + name, plot], errors="coerce")
            rows.append(data)
            labels.append({"season": "2324", "date": date, "plot": plot.upper(), "yield_raw_g_plot": pd.to_numeric(frame.loc["Yield (g)", plot], errors="coerce"), "source": str(path.relative_to(ROOT))})
    path = ROOT / "analysis/yolo_recount_2526/yolo_counts_2526.csv"
    sources.append(path)
    counts_26 = pd.read_csv(path, dtype={"season": str})
    for r in counts_26.itertuples(index=False):
        data = {"season": "2526", "date": pd.Timestamp(r.date), "plot": str(r.plot).upper(), "source": str(path.relative_to(ROOT)), "status": r.status, "plant_tracks": r.plant_count}
        for code in (*STAGES, "R"):
            data[code + "_raw"] = getattr(r, code)
        rows.append(data)
    workbook = ROOT / "check-in & data-col 2526.xlsx"
    sources.append(workbook)
    y26, audit26 = load_workbook_yields(workbook)
    for r in y26.itertuples(index=False):
        labels.append({"season": "2526", "date": pd.Timestamp(r.date), "plot": r.plot.upper(), "yield_raw_g_plot": r.yield_g, "source": f"{workbook.name}:{r.source_sheet}!{r.source_cell}"})
    observations = pd.DataFrame(rows)
    yields = pd.DataFrame(labels)
    for frame in (observations, yields):
        assert not frame.duplicated(["season", "date", "plot"]).any()
    observations["scale_to_ten_plants"] = observations.season.map({"2324": .5, "2526": 1.0})
    yields["scale_to_ten_plants"] = yields.season.map({"2324": .5, "2526": 1.0})
    for code in (*STAGES, "R"):
        observations[code] = observations[code + "_raw"] * observations.scale_to_ten_plants
    yields["yield_g_10plants"] = yields.yield_raw_g_plot * yields.scale_to_ten_plants
    assert yields.yield_g_10plants.dropna().ge(0).all()
    assert observations[list(STAGES)].dropna().ge(0).all().all()
    return observations, yields, audit26, sources


def make_samples(obs, yields, include_outlier=False):
    obs = obs.copy()
    obs["valid"] = obs.status.eq("complete") & obs[list(STAGES)].notna().all(axis=1) & obs[list(STAGES)].ge(0).all(axis=1)
    date_audit = obs.groupby(["season", "date"]).agg(n_rows=("plot", "size"), n_valid=("valid", "sum"), median_plant_tracks=("plant_tracks", "median")).reset_index()
    date_audit["excluded"] = False
    date_audit["reason"] = ""
    bad = date_audit.season.eq("2526") & date_audit.median_plant_tracks.gt(20)
    if not include_outlier:
        date_audit.loc[bad, "excluded"] = True
        date_audit.loc[bad, "reason"] = "median tracked plants >20; 10 planted; likely duplicate tracks"
    obs = obs.merge(date_audit[["season", "date", "excluded"]], on=["season", "date"], validate="many_to_one")
    obs = obs[obs.valid & ~obs.excluded].sort_values(["season", "plot", "date"])
    valid_y = yields.dropna(subset=["yield_g_10plants"]).copy()
    records = []
    for (season, plot), group in obs.groupby(["season", "plot"]):
        group = group.sort_values("date")
        harvest = valid_y[(valid_y.season == season) & (valid_y["plot"] == plot)].sort_values("date")
        for idx, row in enumerate(group.itertuples(index=False)):
            history = group.iloc[max(0, idx - 2):idx + 1]
            values = np.pad(history[list(STAGES)].to_numpy(dtype=float), ((3 - len(history), 0), (0, 0)), mode="edge")
            for horizon in HORIZONS:
                lead = (harvest.date - row.date).dt.days
                options = harvest[(lead > 0) & ((lead - horizon).abs() <= 2)]
                if options.empty:
                    continue
                options = options.assign(offset=(lead.loc[options.index] - horizon).abs())
                target = options.sort_values(["offset", "date"]).iloc[0]
                record = {"sample_id": f"{season}_h{horizon}_{row.date:%Y%m%d}_{plot}", "season": season, "plot": plot,
                          "origin_date": row.date, "target_date": target.date, "horizon_days": horizon,
                          "actual_lead_days": int((target.date - row.date).days), "history_count": len(history),
                          "history_dates": "|".join(history.date.dt.strftime("%Y-%m-%d")),
                          "yield_g_10plants": float(target.yield_g_10plants), "yield_raw_g_plot": float(target.yield_raw_g_plot)}
                for step in range(3):
                    for j, code in enumerate(STAGES):
                        record[f"{code}_{step}"] = values[step, j]
                record["R_current"] = float(row.R)
                records.append(record)
    samples = pd.DataFrame(records)
    assert samples.sample_id.is_unique and samples.target_date.gt(samples.origin_date).all()
    return samples, date_audit


def features(frame, representation):
    latest = frame[[f"{c}_2" for c in STAGES]].to_numpy(dtype=float)
    if representation == "current":
        return np.log1p(latest)
    history = frame[[f"{c}_{i}" for i in range(3) for c in STAGES]].to_numpy(dtype=float)
    if representation == "history":
        return np.log1p(history)
    if representation == "delta":
        prior = frame[[f"{c}_0" for c in STAGES]].to_numpy(dtype=float)
        return np.column_stack((np.log1p(latest), np.log1p(latest) - np.log1p(prior)))
    if representation == "red_sensitivity":
        return np.column_stack((np.log1p(latest), np.log1p(frame.R_current.to_numpy(dtype=float))))
    raise ValueError(representation)


def candidates():
    return {
        "Train median": (None, "current", "raw"),
        "Train mean": (None, "current", "raw"),
        "Ridge current": (make_pipeline(StandardScaler(), Ridge(alpha=10)), "current", "raw"),
        "Ridge history": (make_pipeline(StandardScaler(), Ridge(alpha=30)), "history", "raw"),
        "Ridge delta": (make_pipeline(StandardScaler(), Ridge(alpha=20)), "delta", "raw"),
        "Ridge log target": (make_pipeline(StandardScaler(), Ridge(alpha=20)), "current", "log"),
        "Huber current": (make_pipeline(StandardScaler(), HuberRegressor(epsilon=1.35, alpha=10, max_iter=500)), "current", "raw"),
        "RF current": (RandomForestRegressor(n_estimators=160, min_samples_leaf=5, max_features=.8, random_state=42, n_jobs=1), "current", "raw"),
        "RF history": (RandomForestRegressor(n_estimators=160, min_samples_leaf=5, max_features=.8, random_state=42, n_jobs=1), "history", "raw"),
        "ExtraTrees current": (ExtraTreesRegressor(n_estimators=160, min_samples_leaf=5, max_features=.8, random_state=42, n_jobs=1), "current", "raw"),
        "HGB current": (HistGradientBoostingRegressor(max_iter=100, learning_rate=.05, max_leaf_nodes=7, min_samples_leaf=15, l2_regularization=10, random_state=42), "current", "raw"),
    }


def predict(name, spec, train, test):
    estimator, representation, target_scale = spec
    y = train.yield_g_10plants.to_numpy(dtype=float)
    if name == "Train median":
        return np.full(len(test), np.median(y))
    if name == "Train mean":
        return np.full(len(test), np.mean(y))
    model = clone(estimator)
    fit_y = np.log1p(y) if target_scale == "log" else y
    model.fit(features(train, representation), fit_y)
    result = model.predict(features(test, representation))
    if target_scale == "log":
        result = np.expm1(np.clip(result, -10, 15))
    return np.maximum(0, result)


def metric(y, p):
    return {"MAE_g_10plants": mean_absolute_error(y, p), "RMSE_g_10plants": np.sqrt(mean_squared_error(y, p)),
            "R2": r2_score(y, p) if len(y) > 1 else np.nan, "bias_g_10plants": float(np.mean(p-y)),
            "observed_mean_g_10plants": float(np.mean(y)), "predicted_mean_g_10plants": float(np.mean(p))}


def eval_models(samples, specs):
    preds, fits = [], []
    for horizon in HORIZONS:
        h = samples[samples.horizon_days.eq(horizon)]
        for season in SEASONS:
            local = h[h.season.eq(season)]
            for origin, test in local.groupby("origin_date", sort=True):
                train = local[local.target_date.lt(origin)]
                if train.target_date.nunique() < 2:
                    fits.append({"horizon_days": horizon, "scenario": f"forward_{season}", "origin_date": origin,
                                 "n_train": len(train), "n_test": len(test), "status": "unavailable: fewer than two completed target dates"})
                    continue
                for name, spec in specs.items():
                    p = predict(name, spec, train, test)
                    fits.append({"horizon_days": horizon, "scenario": f"forward_{season}", "origin_date": origin,
                                 "model": name, "n_train": len(train), "n_test": len(test), "train_latest_target": train.target_date.max(),
                                 "status": "fit"})
                    for r, v in zip(test.itertuples(index=False), p):
                        preds.append({"scenario": f"forward_{season}", "model": name, "sample_id": r.sample_id,
                                      "horizon_days": horizon, "season": season, "plot": r.plot, "origin_date": r.origin_date,
                                      "target_date": r.target_date, "observed_g_10plants": r.yield_g_10plants, "predicted_g_10plants": v})
        train = h[h.season.eq("2324")]
        test = h[h.season.eq("2526")]
        for name, spec in specs.items():
            p = predict(name, spec, train, test)
            fits.append({"horizon_days": horizon, "scenario": "transfer_2324_to_2526", "model": name, "n_train": len(train),
                         "n_test": len(test), "train_latest_target": train.target_date.max(), "status": "fit"})
            for r, v in zip(test.itertuples(index=False), p):
                preds.append({"scenario": "transfer_2324_to_2526", "model": name, "sample_id": r.sample_id,
                              "horizon_days": horizon, "season": r.season, "plot": r.plot, "origin_date": r.origin_date,
                              "target_date": r.target_date, "observed_g_10plants": r.yield_g_10plants, "predicted_g_10plants": v})
    predictions = pd.DataFrame(preds)
    rows = []
    for (scenario, horizon, name), part in predictions.groupby(["scenario", "horizon_days", "model"]):
        row = {"scenario": scenario, "horizon_days": horizon, "model": name, "n": len(part),
               "n_target_dates": part.target_date.nunique(), "n_plots": part["plot"].nunique()}
        row.update(metric(part.observed_g_10plants.to_numpy(), part.predicted_g_10plants.to_numpy()))
        rows.append(row)
    return predictions, pd.DataFrame(rows), pd.DataFrame(fits)


def select_models(metrics):
    selected = []
    for h in HORIZONS:
        validation = metrics[(metrics.scenario == "forward_2324") & (metrics.horizon_days == h)]
        baseline = validation[validation.model.eq("Train median")]
        if validation.empty or baseline.empty:
            selected.append({"horizon_days": h, "selected_model": "Train median", "reason": "No eligible chronological training-season validation; fallback fixed in advance"})
            continue
        learned = validation[~validation.model.isin(["Train median", "Train mean"])].sort_values(["MAE_g_10plants", "model"])
        best = learned.iloc[0]
        base = baseline.iloc[0]
        if best.MAE_g_10plants < base.MAE_g_10plants:
            selected.append({"horizon_days": h, "selected_model": best.model, "reason": "Lowest training-season chronological MAE; beat median baseline"})
        else:
            selected.append({"horizon_days": h, "selected_model": "Train median", "reason": "No learned candidate beat median baseline on training-season chronological validation"})
    return pd.DataFrame(selected)


def cluster_ci(predictions, selected):
    rng = np.random.default_rng(20261125)
    result = []
    for row in selected.itertuples(index=False):
        subset = predictions[(predictions.scenario == "transfer_2324_to_2526") & (predictions.horizon_days == row.horizon_days)]
        chosen = subset[subset.model == row.selected_model]
        baseline = subset[subset.model == "Train median"]
        paired = chosen.merge(baseline[["sample_id", "predicted_g_10plants"]], on="sample_id", suffixes=("", "_baseline"), validate="one_to_one")
        dates = paired.target_date.unique()
        differences = []
        for _ in range(2000):
            sampled = rng.choice(dates, size=len(dates), replace=True)
            block = pd.concat([paired[paired.target_date.eq(day)] for day in sampled], ignore_index=True)
            differences.append(np.abs(block.predicted_g_10plants - block.observed_g_10plants).mean() -
                               np.abs(block.predicted_g_10plants_baseline - block.observed_g_10plants).mean())
        result.append({"horizon_days": row.horizon_days, "model": row.selected_model, "target_date_clusters": len(dates),
                       "MAE_difference_vs_median_g_10plants": float(np.mean(np.abs(paired.predicted_g_10plants-paired.observed_g_10plants) - np.abs(paired.predicted_g_10plants_baseline-paired.observed_g_10plants))),
                       "bootstrap_95_low": float(np.quantile(differences, .025)), "bootstrap_95_high": float(np.quantile(differences, .975))})
    return pd.DataFrame(result)


def further_analysis(observations, yields, samples, predictions, selection, specs):
    """Exploratory checks kept separate from the preselected primary result."""
    sensitivity = []
    with_outlier, _ = make_samples(observations, yields, include_outlier=True)
    for horizon in HORIZONS:
        for label, sample_set in (("primary_qc", samples), ("include_2526_0223", with_outlier)):
            part = sample_set[sample_set.horizon_days.eq(horizon)]
            train = part[part.season.eq("2324")]
            test = part[part.season.eq("2526")]
            for name in ("Train median", "RF history", "ExtraTrees current", "Ridge history"):
                p = predict(name, specs[name], train, test)
                sensitivity.append({"analysis": "date_qc", "variant": label, "horizon_days": horizon, "model": name,
                                    "n": len(test), "target_dates": test.target_date.nunique(), **metric(test.yield_g_10plants.to_numpy(), p)})
        part = samples[samples.horizon_days.eq(horizon)]
        train = part[part.season.eq("2324")]
        test = part[part.season.eq("2526")]
        for name, spec in (("Ridge current + red", (make_pipeline(StandardScaler(), Ridge(alpha=10)), "red_sensitivity", "raw")),
                           ("Ridge current", specs["Ridge current"])):
            p = predict(name, spec, train, test)
            sensitivity.append({"analysis": "red_ablation", "variant": "primary_qc", "horizon_days": horizon, "model": name,
                                "n": len(test), "target_dates": test.target_date.nunique(), **metric(test.yield_g_10plants.to_numpy(), p)})
    dates = []
    for row in selection.itertuples(index=False):
        part = predictions[(predictions.scenario == "transfer_2324_to_2526") &
                           (predictions.horizon_days == row.horizon_days) &
                           (predictions.model == row.selected_model)]
        for day, block in part.groupby("target_date"):
            dates.append({"horizon_days": row.horizon_days, "model": row.selected_model, "target_date": day,
                          "n": len(block), **metric(block.observed_g_10plants.to_numpy(), block.predicted_g_10plants.to_numpy())})
    return pd.DataFrame(sensitivity), pd.DataFrame(dates)


def save_selected_models(samples, predictions, selection, specs):
    folder = OUT / "models"
    folder.mkdir(exist_ok=True)
    checks = []
    for row in selection.itertuples(index=False):
        train = samples[(samples.season == "2324") & (samples.horizon_days == row.horizon_days)]
        test = samples[(samples.season == "2526") & (samples.horizon_days == row.horizon_days)]
        estimator, representation, target_scale = specs[row.selected_model]
        bundle = {"model_name": row.selected_model, "horizon_days": row.horizon_days,
                  "representation": representation, "target_scale": target_scale,
                  "input_stages": list(STAGES), "input_unit": "counts per 10 planted plants",
                  "output_unit": "g per 10 planted plants per observed harvest",
                  "training_season": "2324", "n_training_samples": len(train)}
        y = train.yield_g_10plants.to_numpy(dtype=float)
        if estimator is None:
            bundle["constant"] = float(np.median(y) if row.selected_model == "Train median" else np.mean(y))
        else:
            fitted = clone(estimator)
            fitted.fit(features(train, representation), np.log1p(y) if target_scale == "log" else y)
            bundle["estimator"] = fitted
        path = folder / f"selected_h{row.horizon_days}.joblib"
        joblib.dump(bundle, path)
        loaded = joblib.load(path)
        if "constant" in loaded:
            pred = np.full(len(test), loaded["constant"])
        else:
            pred = loaded["estimator"].predict(features(test, loaded["representation"]))
            if loaded["target_scale"] == "log":
                pred = np.expm1(np.clip(pred, -10, 15))
            pred = np.maximum(0, pred)
        prior = predictions[(predictions.scenario == "transfer_2324_to_2526") &
                            (predictions.horizon_days == row.horizon_days) &
                            (predictions.model == row.selected_model)].sort_values("sample_id")
        actual = pd.DataFrame({"sample_id": test.sample_id.to_numpy(), "pred": pred}).sort_values("sample_id")
        max_diff = float(np.max(np.abs(actual.pred.to_numpy() - prior.predicted_g_10plants.to_numpy())))
        assert max_diff < 1e-8
        checks.append({"horizon_days": row.horizon_days, "model": row.selected_model, "n_reload_predictions": len(test), "max_abs_difference_g": max_diff})
    pd.DataFrame(checks).to_csv(OUT / "model_reload_qa.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    observations, yields, workbook_audit, sources = load_sources()
    samples, date_audit = make_samples(observations, yields)
    specs = candidates()
    predictions, metrics, fit_audit = eval_models(samples, specs)
    selection = select_models(metrics)
    save_selected_models(samples, predictions, selection, specs)
    ci = cluster_ci(predictions, selection)
    sensitivity, date_errors = further_analysis(observations, yields, samples, predictions, selection, specs)
    for name, frame in (("yolo_observations", observations), ("yield_audit", yields), ("workbook_audit", workbook_audit),
                        ("date_qc", date_audit), ("samples", samples), ("predictions", predictions),
                        ("metrics", metrics), ("fit_audit", fit_audit), ("selection", selection), ("bootstrap", ci),
                        ("sensitivity", sensitivity), ("date_errors", date_errors)):
        frame.to_csv(OUT / f"{name}.csv", index=False)
    audit = {"scope": "YOLO FL/G/W/P only; 2324 and 2526; 2425 excluded", "target": "g per 10 planted plants per observed harvest",
             "scaling": {"2324": .5, "2526": 1.0}, "scaled_fields": ["harvest yield", "YOLO counts FL/G/W/P/R"],
             "predictors": "YOLO FL/G/W/P at or before image origin; log1p and temporal derivatives permitted; no manual, canopy, weather, red, plot ID, date or prior yield in main models",
             "match_rule": "nearest observed future harvest to origin+7/14/21 days within ±2 days; blanks excluded, numeric zero retained",
             "quality_control": "Exclude 2526-02-23 where median tracked plants exceeds 20 for a 10-plant plot; 2526-01-12 with 24 plots retained; no manual-based QC",
             "selection": "For each horizon, choose lowest MAE learned model on forward_2324 only if it beats Train median; never choose on 2526 transfer",
             "candidate_settings": {name: {"estimator": str(spec[0]), "representation": spec[1], "target_scale": spec[2]} for name, spec in specs.items()},
             "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sources},
             "sample_counts": {f"{s}_h{h}": len(g) for (s, h), g in samples.groupby(["season", "horizon_days"])},
             "software": {"pandas": pd.__version__, "scikit_learn": __import__("sklearn").__version__, "numpy": np.__version__}}
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(selection.to_string(index=False))
    print(metrics[metrics.scenario.eq("transfer_2324_to_2526")].sort_values(["horizon_days", "MAE_g_10plants"]).to_string(index=False))


if __name__ == "__main__":
    main()
