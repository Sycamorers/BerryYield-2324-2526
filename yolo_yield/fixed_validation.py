"""Run the fixed train/validation benchmark and matched correlation study."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .algorithm_comparison import INPUTS, METHODS, SEEDS, design, fit_predict
from .benchmark import META, TRAIT_PATH, add_traits, labeled, phase_dates, score
from .current_roundness import with_roundness
from .data import AREA_M2, HORIZONS, ROOT, load_sources, prepare_counts

MAIN = "February validation"
JANUARY = "January block"
FORWARD = "2324 to 2526"
REVERSE = "2526 to 2324"
WITHOUT = "YOLO only"
WITH = "YOLO + roundness"
FEATURE_LABELS = {"FL": "Flower", "G": "Green", "W": "White", "P": "Pink", "roundness": "Roundness"}
VALIDATION_START = pd.Timestamp("2026-02-09")
VALIDATION_END = pd.Timestamp("2026-02-16")
JANUARY_START = pd.Timestamp("2026-01-12")
JANUARY_END = pd.Timestamp("2026-01-26")


@dataclass
class Split:
    name: str
    horizon: int
    train: pd.DataFrame
    val: pd.DataFrame


def partition(samples):
    for h in HORIZONS:
        part = samples[samples["horizon_days"].eq(h)]
        recent = part[part["season"].eq("2526")]
        old = part[part["season"].eq("2324")]
        for name, start, end in (
            (MAIN, VALIDATION_START, VALIDATION_END), (JANUARY, JANUARY_START, JANUARY_END),
        ):
            yield Split(name, h, part[part["target_date"].lt(start)],
                        recent[recent["origin_date"].between(start, end)])
        yield Split(FORWARD, h, old, recent)
        yield Split(REVERSE, h, recent, old)


def fit_split(split):
    train, val = split.train, split.val
    if train.empty or val.empty or set(train["sample_id"]) & set(val["sample_id"]):
        raise ValueError(f"Invalid validation sets for {split.name}, {split.horizon} days")
    if split.name != REVERSE and train["target_date"].max() >= val["origin_date"].min():
        raise ValueError(f"Training harvests overlap validation in {split.name}")
    base = val[META].assign(split=split.name)
    target = train["yield_g_m2"].to_numpy()
    forecasts = []
    with threadpool_limits(limits=1):
        for feature_set, transform in ((WITHOUT, design), (WITH, with_roundness)):
            x, vx = transform(train), transform(val)
            for method in METHODS:
                p = fit_predict(method, x, target, vx)
                if not np.isfinite(p).all():
                    raise ValueError(f"Nonfinite output in {split.name}, {method}")
                forecasts.append(base.assign(model=method, features=feature_set, prediction_g_m2=p))
    return pd.concat(forecasts, ignore_index=True)


def audit_split(split):
    train, val = split.train, split.val
    seasons = train["season"].value_counts()
    return {
        "split": split.name, "horizon_days": split.horizon, "train_n": len(train), "val_n": len(val),
        "train_n_2324": seasons.get("2324", 0), "train_n_2526": seasons.get("2526", 0),
        "latest_train_harvest": train["target_date"].max(),
        "val_scan_dates": "|".join(d.date().isoformat() for d in sorted(val["origin_date"].unique())),
        "val_harvest_dates": "|".join(d.date().isoformat() for d in sorted(val["target_date"].unique())),
        "train_ids": "|".join(train["sample_id"]), "val_ids": "|".join(val["sample_id"]),
    }


def correlations(splits):
    output = []
    for split in splits:
        if split.name != MAIN:
            continue
        for label, grp in (
            ("Training pooled", split.train),
            ("Training 2324", split.train[split.train["season"].eq("2324")]),
            ("Training 2526", split.train[split.train["season"].eq("2526")]),
            ("Fixed validation 2526", split.val),
        ):
            y = grp["yield_g_m2"]
            date = [grp["season"], grp["target_date"]]
            centered_y = y - y.groupby(date).transform("mean")
            for feature, title in FEATURE_LABELS.items():
                x = grp[f"{feature}_2"]
                centered_x = x - x.groupby(date).transform("mean")
                output.append({
                    "subset": label, "horizon_days": split.horizon, "feature": title, "pairs": len(grp),
                    "harvest_dates": grp["target_date"].nunique(),
                    "pearson_r": x.corr(y), "spearman_rho": x.corr(y, method="spearman"),
                    "within_harvest_date_pearson_r": centered_x.corr(centered_y),
                })
    return pd.DataFrame(output)


def matched_errors(predictions):
    keys = ["split", "model", "horizon_days", "sample_id"]
    columns = [*keys, "target_date", "yield_g_m2", "prediction_g_m2"]
    without = predictions.loc[predictions["features"].eq(WITHOUT), columns]
    with_trait = predictions.loc[predictions["features"].eq(WITH), [*keys, "prediction_g_m2"]]
    paired = without.merge(with_trait, on=keys, suffixes=("_without", "_with"), validate="one_to_one")
    if len(paired) * 2 != len(predictions):
        raise ValueError("Different validation samples in the paired feature comparison")
    for name in ("without", "with"):
        paired[f"error_{name}"] = (paired[f"prediction_g_m2_{name}"] - paired["yield_g_m2"]).abs()
    paired["delta_mae_g_m2"] = paired["error_with"] - paired["error_without"]
    per_date = paired.groupby(["split", "model", "horizon_days", "target_date"], as_index=False).agg(
        n=("sample_id", "size"), mae_without=("error_without", "mean"), mae_with=("error_with", "mean"),
        delta_mae_g_m2=("delta_mae_g_m2", "mean"),
    )
    return paired, per_date


def publish_model(out, method, all_samples, splits, predictions):
    features = (*INPUTS, "roundness")
    folder = out / "proposed_model"
    folder.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for split in splits:
            if split.name != MAIN:
                continue
            vx = with_roundness(split.val)
            expected = predictions[
                predictions["model"].eq(method) & predictions["features"].eq(WITH)
                & predictions["split"].eq(MAIN) & predictions["horizon_days"].eq(split.horizon)
            ].set_index("sample_id")
            actual = fit_predict(method, with_roundness(split.train), split.train["yield_g_m2"].to_numpy(),
                                 vx, folder / f"evaluation_h{split.horizon}.joblib",
                                 horizon=split.horizon, features=features)
            np.testing.assert_allclose(actual, expected.loc[split.val["sample_id"], "prediction_g_m2"],
                                       rtol=0, atol=1e-8)
            combined = all_samples[all_samples["horizon_days"].eq(split.horizon)]
            fit_predict(method, with_roundness(combined), combined["yield_g_m2"].to_numpy(),
                        vx, folder / f"latest_h{split.horizon}.joblib",
                        horizon=split.horizon, features=features)


def run(root, analysis, workers):
    out = analysis / "fixed_validation"
    out.mkdir(parents=True, exist_ok=True)
    raw, yields, workbook, paths = load_sources(root)
    counts = prepare_counts(raw)
    phases = phase_dates(yields)
    full = labeled(counts, yields, phases).set_index("sample_id").sort_index()
    traits, samples = add_traits(counts, yields, phases, root)
    check = samples.set_index("sample_id").sort_index()
    pd.testing.assert_frame_equal(full, check[full.columns])
    splits = list(partition(samples))
    print(f"Training {len(METHODS)} methods with both feature sets on "
          f"{len(splits)} fixed split/lead combinations.", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        preds = pd.concat(list(pool.map(fit_split, splits)), ignore_index=True)
    grouped = preds.groupby(["split","model","features","horizon_days"])["sample_id"].agg(frozenset)
    if not grouped.groupby(level=["split","horizon_days"]).nunique().eq(1).all():
        raise ValueError("Unequal evaluation samples across algorithms")
    keys = ["split", "model", "horizon_days", "features"]
    metrics = score(preds, keys)
    overall = metrics.groupby(["split", "model", "features"], as_index=False).agg(
        mae_g_m2=("mae_g_m2", "mean"), rmse_g_m2=("rmse_g_m2", "mean")
    )
    summary = overall.pivot(index=["split","model"], columns="features", values="mae_g_m2").reset_index()
    summary["delta_mae_g_m2"] = summary[WITH] - summary[WITHOUT]
    summary = summary.sort_values(["split", WITHOUT, "model"])
    basis = overall[overall["split"].eq(MAIN)]
    winners = {f: basis[basis["features"].eq(f)].sort_values(["mae_g_m2","model"]).iloc[0]["model"]
               for f in (WITHOUT, WITH)}
    paired, date = matched_errors(preds)
    per_horizon = metrics.pivot(index=["split","model","horizon_days"], columns="features",
                                values="mae_g_m2").reset_index()
    per_horizon["delta_mae_g_m2"] = per_horizon[WITH] - per_horizon[WITHOUT]
    for name, frame in (
        ("metrics", metrics), ("mean_metrics", overall), ("paired_mae", per_horizon),
        ("paired_mae_overall", summary), ("mae_by_harvest_date", date), ("correlations", correlations(splits)),
        ("split_audit", pd.DataFrame(audit_split(s) for s in splits)),
        ("yolo_observations", counts), ("harvest_yields", yields), ("workbook_qc", workbook),
        ("model_inputs", traits[["season", "date", "plot", *INPUTS, "roundness", "status", "plant_count"]]),
    ):
        frame.to_csv(out / f"{name}.csv", index=False)
    samples.to_csv(out / "samples.csv.gz", index=False)
    preds.to_csv(out / "predictions.csv.gz", index=False)
    paired.to_csv(out / "paired_predictions.csv.gz", index=False)
    publish_model(out, winners[WITH], samples, splits, preds)
    info = {"main_split": MAIN, "validation_start": VALIDATION_START.date().isoformat(),
            "validation_end": VALIDATION_END.date().isoformat(), "validation_only": True,
            "same_sample_ids": True, "roundness_observations": len(traits),
            "horizons": HORIZONS, "features": FEATURE_LABELS,
            "reference_area_m2": AREA_M2, "algorithms": METHODS, "neural_seeds": SEEDS,
            "validation_winners": winners, "proposed_model": {"name": winners[WITH], "features": WITH},
            "supplementary_splits": [JANUARY, FORWARD, REVERSE],
            "sources_sha256": {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in [*paths, root / TRAIT_PATH]}}
    (out / "audit.json").write_text(json.dumps(info, indent=2) + "\n")
    print(summary[summary["split"].eq(MAIN)].round(3).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.source_root.resolve(), args.analysis, args.workers)


if __name__ == "__main__":
    main()
