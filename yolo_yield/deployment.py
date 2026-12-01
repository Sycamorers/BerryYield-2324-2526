"""Select YOLO-only production models on rolling development origins."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .benchmark import (BASELINES, FEATURES, HOLDOUT, MODELS, NEURAL, SEEDS, HORIZONS,
                        estimator, matrix, model_predictions, sequence)
from .data import histories, prepare_counts
from .model import fit, predict, weighted_median
from .train import BASELINE, candidates, error_metrics, search

import joblib
import numpy as np
import pandas as pd
import torch

from canopy_temporal_benchmark.neural import RecurrentRegressor, TransformerRegressor, predict_neural

COUNT_FEATURES = ("YOLO", "YOLO + red")
TRAINING = ("Pooled", "Recent when available")


def training_rows(train, policy):
    latest = train[train["season"].eq("2526")]
    if policy == "Recent when available" and latest["target_date"].nunique() >= 2:
        return latest
    return train


def key(model, features, training):
    return {"model": model, "feature_set": features, "training": training}


def evaluate_fixed(part):
    development = part[part["target_date"].lt(HOLDOUT)]
    rows = []
    for origin, test in development[development["season"].eq("2526")].groupby("origin_date"):
        earlier = development[development["target_date"].lt(origin)]
        for training in TRAINING:
            train = training_rows(earlier, training)
            y = train["yield_g_m2"].to_numpy()
            for feature_set in COUNT_FEATURES:
                x, tx = (sequence(frame, FEATURES[feature_set]) for frame in (train, test))
                for model in MODELS:
                    if model in BASELINES:
                        continue
                    p, _ = model_predictions(model, x, y, tx)
                    rows.append(key(model, feature_set, training) | {
                        "origin_date": origin, "mae_g_m2": (test["yield_g_m2"] - p).abs().mean()})
    return pd.DataFrame(rows)


def predict_bundle(bundle, frame):
    if bundle["engine"] == "tuned":
        return predict(bundle["fit"], frame)
    values = sequence(frame, FEATURES[bundle["feature_set"]])
    if bundle["engine"] == "tabular":
        return bundle["estimator"].predict(matrix(bundle["model"], values)).clip(min=0)
    forecasts = []
    for saved in bundle["checkpoints"]:
        name = bundle["model"]
        model = (TransformerRegressor(saved["input_size"]) if name == "Transformer"
                 else RecurrentRegressor(name, saved["input_size"]))
        model.load_state_dict(saved["state_dict"])
        model.eval()
        standard = (values - np.asarray(saved["x_mean"])) / np.asarray(saved["x_scale"])
        with torch.inference_mode():
            scaled = model(torch.tensor(standard, dtype=torch.float32)).numpy().astype(np.float64)
        prediction = scaled * saved["y_scale"] + saved["y_mean"]
        forecasts.append(prediction.clip(min=0))
    return np.mean(forecasts, axis=0)


def save_bundle(row, train, test, horizon, path):
    name, representation, policy = (row[k] for k in ("model", "feature_set", "training"))
    bundle = key(name, representation, policy) | {"output_unit": "g/m^2", "horizon_days": horizon}
    if policy.startswith("2324 weight"):
        weight = float(policy.rsplit(" ", 1)[-1])
        spec = next(c for c in candidates() if c.name == name)
        selected = fit(spec, train, weight, horizon)
        bundle.update(engine="tuned", fit=selected, train_n=selected["training_counts"])
    else:
        data = training_rows(train, policy)
        x = sequence(data, FEATURES[representation])
        y = data["yield_g_m2"].to_numpy()
        bundle["train_n"] = data["season"].value_counts().to_dict()
        if name in NEURAL:
            temp = path.with_suffix(".pt")
            checkpoints = []
            for seed in SEEDS:
                predict_neural(name, x, y, sequence(test, FEATURES[representation]), seed=seed,
                               bundle_path=temp)
                checkpoints.append(torch.load(temp, map_location="cpu", weights_only=True))
            temp.unlink()
            bundle.update(engine="neural", checkpoints=checkpoints)
        else:
            model = estimator(name)
            model.fit(matrix(name, x), y)
            bundle.update(engine="tabular", estimator=model)
    joblib.dump(bundle, path, compress=3)
    forecast = predict_bundle(bundle, test)
    np.testing.assert_allclose(predict_bundle(joblib.load(path), test), forecast, rtol=0, atol=1e-9)
    return forecast, bundle["train_n"]


def select_horizon(args):
    part, out = args
    h = int(part["horizon_days"].iloc[0])
    train = part[part["target_date"].lt(HOLDOUT)]
    test = part[part["season"].eq("2526") & part["origin_date"].ge(HOLDOUT)]
    if set(train["target_date"]) & set(test["target_date"]):
        raise ValueError("Evaluation labels overlap training")
    _, _, baseline, _, tuned, folds = search(part)
    tuned = tuned[tuned["candidate"].ne(BASELINE)].copy()
    tuned["training"] = tuned["old_season_weight"].map(lambda w: f"2324 weight {w:g}")
    tuned["feature_set"] = "YOLO"
    tuned.loc[~tuned["candidate"].str.endswith("current_immature"), "feature_set"] = "YOLO + red"
    tuned = tuned.rename(columns={"candidate": "model"})
    scores = pd.concat([evaluate_fixed(part), tuned], ignore_index=True)
    keys = ["model", "feature_set", "training"]
    rankings = scores.groupby(keys, as_index=False).agg(
        val_mae_g_m2=("mae_g_m2", "mean"), validation_origins=("origin_date", "nunique")
    ).sort_values(["val_mae_g_m2", *keys]).assign(horizon_days=h)
    if rankings["validation_origins"].nunique() != 1:
        raise ValueError("Configurations have unmatched validation origins")
    best = rankings.iloc[0]
    models = out / "models"
    forecast, freeze_n = save_bundle(best, train, test, h, models / f"evaluation_h{h}.joblib")
    _, latest_n = save_bundle(best, part, test, h, models / f"latest_h{h}.joblib")
    observed = test["yield_g_m2"].to_numpy()
    weight = baseline["old_season_weight"]
    baseline_value = weighted_median(train, weight)
    median = np.full(len(test), baseline_value)
    metrics = best.to_dict() | error_metrics(observed, forecast) | {
        f"baseline_{k}": v for k, v in error_metrics(observed, median).items()}
    metrics |= {"holdout_n": len(test), "holdout_harvest_dates": test["target_date"].nunique(),
        "baseline_val_mae_g_m2": baseline["validation_mae_g_m2"],
        "baseline_2324_weight": weight, "fit_n_2324": freeze_n.get("2324", 0),
        "fit_n_2526": freeze_n.get("2526", 0), "latest_n_2324": latest_n.get("2324", 0),
        "latest_n_2526": latest_n.get("2526", 0), "configuration_count": len(rankings)}
    saved = test[["sample_id", "season", "plot", "horizon_days", "origin_date", "target_date",
                  "yield_g_m2"]].assign(prediction_g_m2=forecast, baseline_g_m2=median)
    return metrics, rankings, scores.assign(horizon_days=h), folds.assign(horizon_days=h), saved


def run(analysis, workers):
    samples = pd.read_csv(analysis / "samples_yolo.csv.gz", dtype={"season": str},
                          parse_dates=["origin_date", "target_date"])
    out = analysis / "deployment"
    (out / "models").mkdir(parents=True, exist_ok=True)
    args = [(samples[samples["horizon_days"].eq(h)], out) for h in HORIZONS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(select_horizon, args))
    metrics = pd.DataFrame([r[0] for r in results])
    metrics.to_csv(out / "metrics.csv", index=False)
    for index, name in enumerate(("rankings", "validation_by_origin", "validation_folds",
                                  "holdout_predictions"), 1):
        pd.concat([r[index] for r in results], ignore_index=True).to_csv(out / f"{name}.csv", index=False)
    print(metrics.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--counts", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--forecast", type=Path, help="Output CSV when applying models")
    parser.add_argument("--evaluation", action="store_true")
    args = parser.parse_args()
    if args.analysis:
        run(args.analysis, args.workers)
    else:
        if not (args.counts and args.models and args.forecast):
            parser.error("Use --analysis to train, or --counts, --models and --forecast to predict")
        raw = pd.read_csv(args.counts, dtype={"season": str})
        frame = pd.DataFrame(histories(prepare_counts(raw)))
        if frame.empty:
            raise ValueError("No valid YOLO observations")
        prefix = "evaluation" if args.evaluation else "latest"
        outputs = []
        for h in HORIZONS:
            bundle = joblib.load(args.models / f"{prefix}_h{h}.joblib")
            data = frame[["season", "plot", "origin_date"]].assign(
                horizon_days=h, forecast_date=frame["origin_date"] + pd.Timedelta(days=h),
                prediction_g_m2=predict_bundle(bundle, frame))
            outputs.append(data)
        args.forecast.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(outputs, ignore_index=True).to_csv(args.forecast, index=False)


if __name__ == "__main__":
    main()
