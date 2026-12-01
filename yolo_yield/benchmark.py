"""Re-run the historical experiment matrix on area-normalized labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import time

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, TweedieRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from canopy_temporal_benchmark.neural import get_config, predict_neural
from canopy_temporal_benchmark.run_benchmark import MODEL_INFO, NEURAL, SEEDS, make_estimator

from .data import AREA_M2, HORIZONS, KEY, ROOT, STAGES, forecast_samples, load_sources, prepare_counts

PHASES = ("Early", "Middle", "Late")
BASELINES = ("Zero", "Train mean", "Train median")
EXTRAS = ("Huber", "Extra trees", "Absolute-loss boosting", "Tweedie")
MODELS = (*MODEL_INFO, *EXTRAS)
COUNTS = list(STAGES[:-1])
TRAITS = ["canopy_pixels", "roundness"]
FEATURES = {
    "YOLO": COUNTS, "YOLO + red": list(STAGES),
    "Canopy": TRAITS[:1], "Roundness": TRAITS[1:],
    "Canopy + roundness": TRAITS, "Canopy + YOLO": [TRAITS[0], *COUNTS],
    "YOLO + roundness": [*COUNTS, TRAITS[1]], "All traits + YOLO": [*COUNTS, *TRAITS],
}
TRAIT_PATH = Path("canopy_pipeline/final_results/gnv_canopy_traits_3years.csv")
HOLDOUT = pd.Timestamp("2026-02-09")
META = ["sample_id", "season", "plot", "horizon_days", "origin_date", "target_date", "phase", "yield_g_m2"]
KEYS = ["dataset", "scenario", "horizon_days", "feature_set", "model"]
SENSITIVITY = ("Train median", "Lag ridge", "Lag random forest", "Extra trees")


@dataclass
class Fold:
    scenario: str
    group: str
    fit_id: str
    train: pd.DataFrame
    test: pd.DataFrame
    feature_sets: tuple
    models: tuple = MODELS


def phase_dates(yields):
    rows = []
    for season, group in yields.dropna(subset=["yield_g_m2"]).groupby("season"):
        for phase, block in zip(PHASES, np.array_split(sorted(group["date"].unique()), 3)):
            rows.extend((season, day, phase) for day in block)
    return pd.DataFrame(rows, columns=["season", "target_date", "phase"])


def labeled(counts, yields, phases):
    return forecast_samples(counts, yields).merge(phases, on=["season", "target_date"], validate="many_to_one")


def add_traits(counts, yields, phases, root):
    traits = pd.read_csv(root / TRAIT_PATH, usecols=KEY + ["canopy_size_pixels", "mean_roundness"],
                         dtype={"season": str}, parse_dates=["date"])
    traits["plot"] = traits["plot"].str.upper()
    traits = traits.rename(columns={"canopy_size_pixels": TRAITS[0], "mean_roundness": TRAITS[1]})
    traits = traits[traits["season"].isin(AREA_M2)]
    merged = counts.merge(traits, on=KEY, how="left", validate="one_to_one")
    valid = (merged["qc"].eq("valid") & np.isfinite(merged[TRAITS]).all(axis=1)
             & merged["canopy_pixels"].gt(0) & merged["roundness"].between(0, 1))
    observations = merged.loc[valid].copy()
    observations["canopy_pixels_raw"] = observations["canopy_pixels"]
    observations["canopy_pixels"] /= observations["reference_area_m2"]
    rows = labeled(observations, yields, phases)
    lookup = observations.set_index(KEY)[TRAITS]
    for step in range(3):
        keys = [(r.season, pd.Timestamp(dates[max(0, step - 3 + len(dates))]), r.plot)
                for r in rows.itertuples(index=False) for dates in (r.history_dates.split("|"),)]
        rows[[f"{col}_{step}" for col in TRAITS]] = lookup.loc[keys].to_numpy()
    return observations, rows


def estimator(name):
    if name == "Huber":
        return make_pipeline(StandardScaler(), HuberRegressor(alpha=10, max_iter=1000))
    if name == "Extra trees":
        return ExtraTreesRegressor(n_estimators=120, min_samples_leaf=5, random_state=42, n_jobs=1)
    if name == "Absolute-loss boosting":
        return HistGradientBoostingRegressor(loss="absolute_error", max_iter=100, max_leaf_nodes=7,
                                            learning_rate=.05, early_stopping=False, random_state=42)
    if name == "Tweedie":
        return make_pipeline(StandardScaler(), TweedieRegressor(power=1.5, alpha=2, max_iter=1000))
    return make_estimator(name)


def sequence(frame, columns):
    return np.stack([frame[[f"{name}_{i}" for name in columns]].to_numpy() for i in range(3)], axis=1)


def matrix(name, values):
    if MODEL_INFO.get(name, ("", "current"))[1] == "history":
        return values.reshape(len(values), -1)
    return values[:, -1]


def model_predictions(name, x, y, test):
    if name in BASELINES:
        return np.full(len(test), {"Zero": 0.0, "Train mean": y.mean(),
                                  "Train median": np.median(y)}[name]), None
    if name in NEURAL:
        per_seed = np.stack([predict_neural(name, x, y, test, seed=seed) for seed in SEEDS]).clip(min=0)
        return per_seed.mean(axis=0), per_seed
    model = estimator(name)
    model.fit(matrix(name, x), y)
    return model.predict(matrix(name, test)).clip(min=0), None


def fit_fold(fold):
    train, test = fold.train, fold.test
    if set(train["sample_id"]) & set(test["sample_id"]):
        raise ValueError(f"Overlap in {fold.fit_id}")
    base = test[META].assign(scenario=fold.scenario, dataset=fold.group, fit_id=fold.fit_id)
    predictions, seed_rows = [], []
    with threadpool_limits(limits=1):
        for feature_set in fold.feature_sets:
            x, tx = (sequence(frame, FEATURES[feature_set]) for frame in (train, test))
            for model in fold.models:
                p, per_seed = model_predictions(model, x, train["yield_g_m2"].to_numpy(), tx)
                if not np.isfinite(p).all():
                    raise ValueError(f"Nonfinite forecast in {fold.fit_id}: {model}")
                data = base.assign(feature_set=feature_set, model=model)
                predictions.append(data.assign(prediction_g_m2=p))
                if per_seed is not None:
                    seed_rows.extend(data.assign(seed=seed, prediction_g_m2=values)
                                     for seed, values in zip(SEEDS, per_seed))
    return pd.concat(predictions, ignore_index=True), seed_rows


def standard_folds(samples, group, features):
    folds, omitted = [], []
    for h in HORIZONS:
        part = samples[samples["horizon_days"].eq(h)]
        for source, target in (("2324", "2526"), ("2526", "2324")):
            a, b = (part[part["season"].eq(s)] for s in (source, target))
            scenario = f"{source}_to_{target}"
            folds.append(Fold(scenario, group, f"{scenario}_h{h}", a, b, features))
            for phase in PHASES:
                tr, te = (f[f["phase"].eq(phase)] for f in (a, b))
                if len(tr) and len(te):
                    folds.append(Fold(f"phase_{scenario}", group, f"{scenario}_h{h}_{phase}", tr, te, features))
                else:
                    omitted.append((group, scenario, h, "", phase, len(tr), len(te), "No phase pairs"))
        for season, local in part.groupby("season"):
            scenario = f"within_{season}"
            for origin, te in local.groupby("origin_date"):
                tr = local[local["target_date"].lt(origin)]
                fit_id = f"{scenario}_h{h}_{origin:%Y%m%d}"
                if tr["target_date"].nunique() < 2:
                    omitted.append((group, scenario, h, origin, "All", len(tr), len(te),
                                    "Fewer than two preceding harvests"))
                    continue
                folds.append(Fold(scenario, group, fit_id, tr, te, features))
                for phase, test in te.groupby("phase"):
                    train = tr[tr["phase"].eq(phase)]
                    if train["target_date"].nunique() >= 2:
                        folds.append(Fold(f"phase_{scenario}", group, f"{fit_id}_{phase}", train, test, features))
                    else:
                        omitted.append((group, scenario, h, origin, phase, len(train), len(test),
                                        "Fewer than two preceding same-phase harvests"))
    return folds, omitted


def score(predictions, keys):
    data = predictions.assign(error=predictions["prediction_g_m2"] - predictions["yield_g_m2"])
    data["absolute"] = data["error"].abs()
    data["squared"] = data["error"] ** 2
    data["actual_squared"] = data["yield_g_m2"] ** 2
    result = data.groupby(keys, as_index=False, observed=True).agg(
        n=("sample_id", "size"), origin_dates=("origin_date", "nunique"),
        harvest_dates=("target_date", "nunique"), mae_g_m2=("absolute", "mean"),
        mse=("squared", "mean"), bias_g_m2=("error", "mean"),
        observed_mean_g_m2=("yield_g_m2", "mean"), predicted_mean_g_m2=("prediction_g_m2", "mean"),
        observed_mean_square=("actual_squared", "mean"),
    )
    variance = result.pop("observed_mean_square") - result["observed_mean_g_m2"] ** 2
    result["r2"] = 1 - result["mse"] / variance.where(variance.gt(1e-12))
    result["rmse_g_m2"] = np.sqrt(result.pop("mse"))
    return result


def paired(predictions, scenarios):
    ids = ["dataset", "model", "feature_set", "horizon_days", "sample_id"]
    parts = []
    for primary, reference in scenarios:
        data = predictions[predictions["scenario"].eq(primary)].merge(
            predictions.loc[predictions["scenario"].eq(reference), ids + ["prediction_g_m2"]],
            on=ids, suffixes=("", "_reference"), validate="one_to_one",
        )
        data["reference"] = reference
        parts.append(data)
    matches = pd.concat(parts)
    keys = KEYS + ["reference", "phase"]
    first = score(matches, keys)
    other = score(matches.assign(prediction_g_m2=matches["prediction_g_m2_reference"]), keys)
    first["reference_mae_g_m2"] = other["mae_g_m2"]
    first["delta_mae_g_m2"] = first["mae_g_m2"] - first["reference_mae_g_m2"]
    return first


def bootstrap(predictions):
    rng = np.random.default_rng(20261202)
    primary = predictions[~predictions["scenario"].str.startswith("phase_") &
                          predictions["dataset"].ne("QC sensitivity")]
    key = [k for k in KEYS if k != "model"] + ["sample_id"]
    baseline = primary[primary["model"].eq("Train median")][key + ["prediction_g_m2"]]
    match = primary[~primary["model"].isin(BASELINES)].merge(
        baseline, on=key, suffixes=("", "_baseline"), validate="many_to_one"
    )
    match["delta"] = ((match["prediction_g_m2"] - match["yield_g_m2"]).abs()
                      - (match["prediction_g_m2_baseline"] - match["yield_g_m2"]).abs())
    result = []
    for names, group in match.groupby(KEYS, sort=False):
        dates = group.groupby("target_date")["delta"].agg(["sum", "count"]).to_numpy()
        lo, hi = np.nan, np.nan
        if len(dates) >= 2:
            totals = dates[rng.integers(len(dates), size=(2000, len(dates)))].sum(axis=1)
            lo, hi = np.quantile(totals[:, 0] / totals[:, 1], [.025, .975])
        result.append(dict(zip(KEYS, names)) | {"harvest_clusters": len(dates),
            "delta_mae_g_m2": group["delta"].mean(), "lo_95": lo, "hi_95": hi})
    return pd.DataFrame(result)


def descriptive(counts, harvests, full, matched, out):
    variables = [f"{s}_m2" for s in STAGES]
    table = counts[counts["qc"].eq("valid")].groupby("season")[variables].describe()
    table.columns = ["_".join(c) for c in table.columns]
    table.to_csv(out / "count_distributions.csv")
    harvests.groupby("season")["yield_g_m2"].describe().to_csv(out / "yield_distributions.csv")
    correlations, shift = [], []
    for dataset, samples, features in (("YOLO available", full, STAGES),
                                        ("Matched traits", matched, (*STAGES, *TRAITS))):
        for (season, h), part in samples.groupby(["season", "horizon_days"]):
            for feature in features:
                x, y = part[f"{feature}_2"], part["yield_g_m2"]
                correlations.append((dataset, season, h, feature, len(part),
                                     part["target_date"].nunique(), x.corr(y), x.corr(y, method="spearman")))
        for h, part in samples.groupby("horizon_days"):
            for a, b in (("2324", "2526"), ("2526", "2324")):
                for feature in features:
                    x = part.loc[part["season"].eq(a), f"{feature}_2"]
                    y = part.loc[part["season"].eq(b), f"{feature}_2"]
                    shift.append((dataset, h, a, b, feature, x.min(), x.max(), y.min(), y.max(),
                                  ((y < x.min()) | (y > x.max())).mean()))
    pd.DataFrame(correlations, columns=["dataset","season","horizon_days","feature","n","harvest_dates",
                 "pearson_r","spearman_r"]).to_csv(out / "yield_associations.csv", index=False)
    pd.DataFrame(shift, columns=["dataset","horizon_days","source","target","feature","source_min",
                 "source_max","target_min","target_max","fraction_outside"]).to_csv(out / "input_shift.csv", index=False)


def run(root, out, workers):
    start = time.monotonic()
    raw, harvests, workbook_qc, sources = load_sources(root)
    counts = prepare_counts(raw)
    phases = phase_dates(harvests)
    full = labeled(counts, harvests, phases)
    observations, matched = add_traits(counts, harvests, phases, root)
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in (("samples_yolo", full), ("samples_matched_traits", matched)):
        frame.to_csv(out / f"{name}.csv.gz", index=False)
    descriptive(counts, harvests, full, matched, out)
    folds_a, omitted_a = standard_folds(full, "YOLO available", ("YOLO", "YOLO + red"))
    folds_b, omitted_b = standard_folds(matched, "Matched traits", tuple(FEATURES))
    variant = counts.copy()
    bad = variant["qc"].eq("excluded_duplicate_tracks") & variant[list(STAGES)].notna().all(axis=1)
    variant.loc[bad, "qc"] = "valid"
    variant = labeled(variant, harvests, phases)
    strict_counts = counts[~(counts["season"].eq("2526")
                              & counts["date"].eq(pd.Timestamp("2026-01-12")))]
    strict = labeled(strict_counts, harvests, phases)
    sensitivity = []
    for h in HORIZONS:
        training = full[full["season"].eq("2324") & full["horizon_days"].eq(h)]
        for label, rows in (("Primary QC", full), ("Reinclude February 23", variant),
                            ("Exclude partial January 12", strict)):
            testing = rows[rows["season"].eq("2526") & rows["horizon_days"].eq(h)]
            sensitivity.append(Fold(label, "QC sensitivity", f"{label}_h{h}", training, testing, ("YOLO",), SENSITIVITY))
    folds = sorted(folds_a + folds_b + sensitivity,
                   key=lambda f: len(f.feature_sets) * len(f.train), reverse=True)
    print(f"Starting {len(folds)} fit batches on {workers} workers.", flush=True)
    predictions, seeds, audits = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, ((table, per_seed), fold) in enumerate(zip(pool.map(fit_fold, folds), folds), 1):
            predictions.append(table)
            seeds.extend(per_seed)
            latest = fold.train["target_date"].max()
            earliest = fold.test["origin_date"].min()
            if "within_" in fold.scenario and latest >= earliest:
                raise ValueError(f"Nonchronological fit: {fold.fit_id}")
            audits.append({"dataset": fold.group, "scenario": fold.scenario, "fit_id": fold.fit_id,
                "train_n": len(fold.train), "test_n": len(fold.test), "latest_train_harvest": latest,
                "first_test_origin": earliest, "chronological": latest < earliest,
                "train_sample_ids": "|".join(fold.train["sample_id"]),
                "test_sample_ids": "|".join(fold.test["sample_id"])})
            if i % 10 == 0 or i == len(folds):
                print(f"{i}/{len(folds)} fit batches complete in {time.monotonic()-start:.0f}s", flush=True)
    predictions = pd.concat(predictions, ignore_index=True)
    seeds = pd.concat(seeds, ignore_index=True)
    if predictions.duplicated(KEYS + ["sample_id"]).any():
        raise ValueError("Duplicate scored forecasts")
    summary = score(predictions, KEYS)
    main = summary[~summary["scenario"].str.startswith("phase_") & summary["dataset"].ne("QC sensitivity")]
    ablation = main.pivot(index=["dataset","scenario","horizon_days","model"],
                          columns="feature_set", values="mae_g_m2").reset_index()
    for left, right in (("YOLO + red","YOLO"), ("YOLO + roundness","YOLO"), ("Canopy + YOLO","YOLO"),
                        ("All traits + YOLO","Canopy + YOLO"), ("Canopy + roundness","Canopy")):
        ablation[f"{left} minus {right}"] = ablation[left] - ablation[right]
    ranks = main[~main["model"].isin(BASELINES)].copy()
    ranks["rank"] = ranks.groupby(["dataset","scenario","horizon_days"])["mae_g_m2"].rank()
    ranks = ranks.groupby(["dataset","feature_set","model"], as_index=False).agg(
        mean_mae_rank=("rank","mean"), settings=("rank","size")).sort_values(["dataset","mean_mae_rank"])
    coverage = pd.concat([full.assign(dataset="YOLO available"), matched.assign(dataset="Matched traits")])
    coverage = coverage.groupby(["dataset","season","horizon_days","phase"], as_index=False).agg(
        n=("sample_id","size"), origin_dates=("origin_date","nunique"), harvest_dates=("target_date","nunique"))
    standard = ("2324_to_2526", "2526_to_2324", "within_2324", "within_2526")
    outputs = {
        "benchmark_metrics": summary, "harvest_phase_metrics": score(predictions, KEYS + ["phase"]),
        "date_metrics": score(predictions, KEYS + ["target_date"]),
        "seed_metrics": score(seeds, KEYS + ["seed"]), "sample_coverage": coverage, "phase_dates": phases,
        "unavailable": pd.DataFrame(omitted_a + omitted_b, columns=["dataset","scenario","horizon_days",
                        "origin_date","phase","train_n","test_n","reason"]),
        "feature_ablations": ablation, "rankings": ranks, "bootstrap_vs_median": bootstrap(predictions),
        "matched_phase_training": paired(predictions, [(f"phase_{s}", s) for s in standard]),
        "matched_transfer_within": paired(predictions, [("within_2324","2526_to_2324"), ("within_2526","2324_to_2526")]),
        "matched_trait_observations": observations, "yolo_observations": counts,
        "harvest_yields": harvests, "workbook_qc": workbook_qc,
    }
    for name, frame in outputs.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    for name, frame in (("predictions", predictions), ("seed_predictions", seeds),
                        ("fit_audit", pd.DataFrame(audits))):
        frame.to_csv(out / f"{name}.csv.gz", index=False)
    audit = {"target_unit": "g/m^2 per recorded harvest", "reference_area_m2": AREA_M2,
        "models": list(MODELS), "features": FEATURES,
        "canopy_input": "Mask pixels per reference m^2; image scale is uncalibrated",
        "tabular_settings": {model: str(estimator(model)) for model in MODELS
                             if model not in (*BASELINES, *NEURAL)},
        "neural": get_config() | {"seeds": SEEDS, "input": "Three observations of the chosen feature set",
                                  "input_features_per_step": "Depends on feature set",
                                  "input_normalization": "Per-channel training mean and standard deviation"},
        "prediction_rows": len(predictions), "seed_prediction_rows": len(seeds), "fit_batches": len(folds),
        "available_scans": counts[counts["qc"].eq("valid")].groupby("season").size().to_dict(),
        "matched_trait_scans": observations.groupby("season").size().to_dict(),
        "sources_sha256": {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in [*sources, root / TRAIT_PATH]}, "elapsed_seconds": round(time.monotonic()-start, 1)}
    (out / "benchmark_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.source_root.resolve(), args.out, args.workers)


if __name__ == "__main__":
    main()
