"""Choose one forecasting method on shared YOLO inputs and dated validation."""

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits

from canopy_temporal_benchmark.neural import RecurrentRegressor, TransformerRegressor, predict_neural
from .benchmark import HOLDOUT, META, NEURAL, SEEDS, estimator, score, sequence, standard_folds
from .data import AREA_M2, HORIZONS, STAGES, histories, prepare_counts

INPUTS = STAGES[:4]
METHODS = (
    "OLS", "Quadratic ridge", "Spline ridge", "Ridge", "Log-target ridge", "Huber", "SVR",
    "Random forest", "Extra trees", "Gradient boosting", "Tweedie", "RNN", "LSTM", "Transformer",
)


def make_regressor(name):
    if name == "Quadratic ridge":
        return make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False),
                             Ridge(alpha=20))
    if name == "Ridge":
        return estimator("Lag ridge")
    if name == "Log-target ridge":
        return TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), Ridge(alpha=20)),
            func=np.log1p, inverse_func=np.expm1, check_inverse=False,
        )
    return estimator(name)


def design(frame, features=INPUTS):
    counts = np.log1p(sequence(frame, INPUTS))
    if "roundness" in features:
        return np.concatenate((counts, sequence(frame, ("roundness",))), axis=2)
    return counts


def predict_bundle(bundle, x):
    if "estimator" in bundle:
        return bundle["estimator"].predict(x.reshape(len(x), -1)).clip(min=0)
    methods = {"RNN": RecurrentRegressor, "LSTM": RecurrentRegressor,
               "Transformer": TransformerRegressor}
    method = bundle["method"]
    forecasts = []
    for checkpoint in bundle["seeds"]:
        channels = checkpoint["input_size"]
        model = (methods[method](channels) if method == "Transformer"
                 else methods[method](method, channels))
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        normalized = (x - np.asarray(checkpoint["x_mean"])) / np.asarray(checkpoint["x_scale"])
        with torch.inference_mode():
            normalized_y = model(torch.tensor(normalized, dtype=torch.float32)).numpy().astype(float)
        forecasts.append((normalized_y * checkpoint["y_scale"] + checkpoint["y_mean"]).clip(min=0))
    return np.mean(forecasts, axis=0)


def fit_predict(method, x, y, test, path=None, *, horizon=None, features=INPUTS):
    if method in NEURAL and path is None:
        seed_predictions = [predict_neural(method, x, y, test, seed=seed).clip(min=0)
                            for seed in SEEDS]
        return np.mean(seed_predictions, axis=0)
    bundle = {"method": method, "features": features, "reference_area_m2": AREA_M2,
              "unit": "g/m^2", "horizon_days": horizon}
    if method in NEURAL:
        checkpoints = []
        with tempfile.TemporaryDirectory(prefix="berryyield_neural_") as temp:
            checkpoint = Path(temp) / "seed.pt"
            for seed in SEEDS:
                predict_neural(method, x, y, test, seed=seed, bundle_path=checkpoint)
                checkpoints.append(torch.load(checkpoint, map_location="cpu", weights_only=True))
        bundle["seeds"] = checkpoints
    else:
        bundle["estimator"] = make_regressor(method).fit(x.reshape(len(x), -1), y)
    result = predict_bundle(bundle, test)
    if path is not None:
        joblib.dump(bundle, path, compress=3)
        np.testing.assert_allclose(result, predict_bundle(joblib.load(path), test), atol=1e-10, rtol=0)
    return result


def forecast_fold(args):
    scenario, fit_id, train, test = args
    if set(train["sample_id"]) & set(test["sample_id"]):
        raise ValueError(f"Shared training and testing IDs in {fit_id}")
    if scenario not in ("2526_to_2324", "phase_2526_to_2324"):
        if train["target_date"].max() >= test["origin_date"].min():
            raise ValueError(f"Training labels reach test date in {fit_id}")
    x, testing = (design(frame) for frame in (train, test))
    y = train["yield_g_m2"].to_numpy()
    base = test[META].assign(scenario=scenario, fit_id=fit_id)
    audit = {
        "scenario": scenario, "fit_id": fit_id, "horizon_days": int(test["horizon_days"].iloc[0]),
        "train_n": len(train), "test_n": len(test),
        "latest_training_harvest": train["target_date"].max(),
        "first_test_origin": test["origin_date"].min(),
        "train_ids": "|".join(train["sample_id"]), "test_ids": "|".join(test["sample_id"]),
    }
    with threadpool_limits(limits=1):
        rows = []
        for method in METHODS:
            pred = fit_predict(method, x, y, testing)
            if not np.isfinite(pred).all():
                raise ValueError(f"Nonfinite prediction in {fit_id} ({method})")
            rows.append(base.assign(model=method, prediction_g_m2=pred))
    return pd.concat(rows, ignore_index=True), audit


def dated_folds(samples):
    jobs = []
    for h, part in samples.groupby("horizon_days"):
        available = part[part["target_date"].lt(HOLDOUT)]
        for origin, test in available[available["season"].eq("2526")].groupby("origin_date"):
            train = available[available["target_date"].lt(origin)]
            jobs.append(("validation", f"validation_h{h}_{origin:%Y%m%d}", train, test))
        test = part[part["season"].eq("2526") & part["origin_date"].ge(HOLDOUT)]
        jobs.append(("late_2526", f"late_2526_h{h}", available, test))
    return jobs


def rank(predictions):
    validation = predictions[predictions["scenario"].eq("validation")]
    holdout = predictions[predictions["scenario"].eq("late_2526")]
    origin = score(validation, ["model", "horizon_days", "origin_date"])
    by_lead = origin.groupby(["model", "horizon_days"], as_index=False).agg(
        validation_mae_g_m2=("mae_g_m2", "mean"), validation_origins=("origin_date", "nunique"),
        validation_n=("n", "sum"),
    )
    holdout_metrics = score(holdout, ["model", "horizon_days"]).rename(columns={
        "mae_g_m2": "test_mae_g_m2", "rmse_g_m2": "test_rmse_g_m2", "bias_g_m2": "test_bias_g_m2",
        "n": "test_n",
    })
    by_lead = by_lead.merge(holdout_metrics, on=["model", "horizon_days"], validate="one_to_one")
    overall = by_lead.groupby("model", as_index=False).agg(
        validation_mae_g_m2=("validation_mae_g_m2", "mean"),
        test_mae_g_m2=("test_mae_g_m2", "mean"),
        test_rmse_g_m2=("test_rmse_g_m2", "mean"),
    ).sort_values(["validation_mae_g_m2", "model"]).reset_index(drop=True)
    first = overall.loc[0, "model"]
    overall.insert(0, "validation_rank", np.arange(1, len(overall) + 1))
    overall["proposed"] = overall["model"].eq(first)
    return first, overall, by_lead, origin


def validate_membership(predictions):
    keys = ["scenario", "fit_id", "model"]
    if predictions.duplicated([*keys, "sample_id"]).any():
        raise ValueError("Duplicate method predictions in a fold")
    ids = predictions.groupby(keys)["sample_id"].agg(frozenset).reset_index()
    same = ids.groupby(keys[:2]).agg(matches=("sample_id", "nunique"), models=("model", "nunique"))
    if not (same["matches"].eq(1) & same["models"].eq(len(METHODS))).all():
        raise ValueError("Unequal method evaluation sets")


def run(analysis, workers):
    out = analysis / "algorithm_comparison"
    models = out / "models"
    models.mkdir(parents=True, exist_ok=True)
    samples = pd.read_csv(analysis / "samples_yolo.csv.gz", dtype={"season": str},
                          parse_dates=["origin_date", "target_date"])
    diagnostic_folds, _ = standard_folds(samples, "YOLO only", ("YOLO",))
    jobs = dated_folds(samples) + [(f.scenario, f.fit_id, f.train, f.test) for f in diagnostic_folds]
    print(f"Fitting {len(METHODS)} algorithms on {len(jobs)} common dated comparisons.", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(forecast_fold, jobs))
    predictions = pd.concat([item[0] for item in results], ignore_index=True)
    validate_membership(predictions)
    model, overall, by_lead, origins = rank(predictions)
    with threadpool_limits(limits=1):
        for h, part in samples.groupby("horizon_days"):
            train = part[part["target_date"].lt(HOLDOUT)]
            test = part[part["season"].eq("2526") & part["origin_date"].ge(HOLDOUT)]
            expected = predictions.loc[predictions["scenario"].eq("late_2526") &
                                       predictions["horizon_days"].eq(h) &
                                       predictions["model"].eq(model)].set_index("sample_id")
            actual = fit_predict(model, design(train), train["yield_g_m2"].to_numpy(), design(test),
                                 models / f"evaluation_h{h}.joblib", horizon=int(h))
            np.testing.assert_allclose(actual, expected.loc[test["sample_id"], "prediction_g_m2"],
                                       rtol=0, atol=1e-8)
            fit_predict(model, design(part), part["yield_g_m2"].to_numpy(), design(test),
                        models / f"latest_h{h}.joblib", horizon=int(h))
    diagnostic = predictions[~predictions["scenario"].isin(["validation", "late_2526"])]
    columns = ["scenario", "horizon_days", "model"]
    for name, frame in (
        ("ranking", overall), ("comparison_by_lead", by_lead), ("validation_by_origin", origins),
        ("fold_audit", pd.DataFrame(item[1] for item in results)),
        ("robustness_metrics", score(diagnostic, columns)),
        ("harvest_phase_metrics", score(diagnostic, [*columns, "phase"])),
        ("late_test_predictions", predictions[predictions["scenario"].eq("late_2526")]),
    ):
        frame.to_csv(out / f"{name}.csv", index=False)
    predictions.to_csv(out / "all_predictions.csv.gz", index=False)
    info = {
        "proposed_method": model, "cutoff": HOLDOUT.date().isoformat(), "features": INPUTS,
        "observations_per_forecast": 3, "reference_area_m2": AREA_M2, "training": "Pooled 2324 and available 2526",
        "ranking": "MAE averaged over rolling 2526 origins within lead, then equally across the three leads",
        "neural_seeds": SEEDS, "methods": METHODS,
        "estimators": {m: str(make_regressor(m)) for m in METHODS if m not in NEURAL},
    }
    (out / "selection.json").write_text(json.dumps(info, indent=2) + "\n")
    print(overall.to_string(index=False), flush=True)


def predict(counts, models, out, evaluation):
    raw = pd.read_csv(counts, dtype={"season": str})
    prefix = "evaluation" if evaluation else "latest"
    bundles = {h: joblib.load(models / f"{prefix}_h{h}.joblib") for h in HORIZONS}
    layouts = {tuple(bundle["features"]) for bundle in bundles.values()}
    if len(layouts) != 1:
        raise ValueError("All horizons must have identical features")
    features = layouts.pop()
    prepared = prepare_counts(raw, stages=INPUTS)
    extra = tuple(name for name in features if name not in INPUTS)
    if "roundness" in extra:
        if "roundness" not in prepared:
            raise ValueError("The model requires a roundness column with values between 0 and 1")
        value = pd.to_numeric(prepared["roundness"], errors="coerce")
        prepared["roundness"] = value
        prepared.loc[~value.between(0, 1), "qc"] = "invalid_roundness"
    frame = pd.DataFrame(histories(prepared, stages=INPUTS, traits=extra))
    if frame.empty:
        raise ValueError("No valid YOLO observations for the specified features")
    x = design(frame, features)
    outputs = []
    for h, bundle in bundles.items():
        outputs.append(frame[["season", "plot", "origin_date"]].assign(
            model=bundle["method"], horizon_days=h, prediction_g_m2=predict_bundle(bundle, x),
        ))
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(outputs, ignore_index=True).to_csv(out, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--analysis", type=Path, required=True)
    train.add_argument("--workers", type=int, default=6)
    inference = commands.add_parser("predict")
    inference.add_argument("--counts", type=Path, required=True)
    inference.add_argument("--models", type=Path, required=True)
    inference.add_argument("--out", type=Path, required=True)
    inference.add_argument("--evaluation", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        run(args.analysis, args.workers)
    else:
        predict(args.counts, args.models, args.out, args.evaluation)


if __name__ == "__main__":
    main()
