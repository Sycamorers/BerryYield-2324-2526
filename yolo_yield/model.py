"""Count-only feature representations and fitted forecast bundles."""

from dataclasses import dataclass

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, TweedieRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import AREA_M2, STAGES


@dataclass(frozen=True)
class Candidate:
    name: str
    representation: str
    estimator: object
    target_transform: str = "identity"


def features(frame, representation):
    use_red = representation != "current_immature"
    stages = STAGES if use_red else STAGES[:-1]
    current = frame[[f"{stage}_2" for stage in stages]].to_numpy(dtype=float)
    if representation.startswith("current"):
        return np.log1p(current)
    history = frame[[f"{stage}_{i}" for i in range(3) for stage in STAGES]].to_numpy(dtype=float)
    if representation == "history":
        return np.log1p(history)
    stage_total = current.sum(axis=1)
    immature = current[:, 1:3].sum(axis=1)
    ripening = current[:, 3:].sum(axis=1)
    previous = np.log1p(history[:, :len(STAGES)])
    days = frame["lag_days"].to_numpy(dtype=float)
    weekly_change = (np.log1p(current) - previous) * (7 / np.maximum(days, 7))[:, None]
    return np.column_stack((
        np.log1p(current), np.log1p(stage_total), np.log1p(immature), np.log1p(ripening),
        ripening / np.maximum(stage_total, 1), weekly_change,
    ))


def candidates():
    models = []
    for representation in ("current_immature", "current_all", "history", "phenology"):
        for alpha in (1, 20, 100):
            models.append(Candidate(
                f"Ridge {alpha} / {representation}", representation,
                make_pipeline(StandardScaler(), Ridge(alpha=alpha)),
            ))
        models.extend((
            Candidate(f"Log ridge / {representation}", representation,
                      make_pipeline(StandardScaler(), Ridge(alpha=20)), "log1p"),
            Candidate(f"Extra trees / {representation}", representation,
                      ExtraTreesRegressor(n_estimators=80, min_samples_leaf=8,
                                          max_features=0.9, random_state=2026, n_jobs=1)),
            Candidate(f"Histogram boosting / {representation}", representation,
                      HistGradientBoostingRegressor(loss="absolute_error", max_iter=100,
                                                    learning_rate=0.06, max_leaf_nodes=7,
                                                    min_samples_leaf=15, l2_regularization=8,
                                                    random_state=2026)),
            Candidate(f"Tweedie / {representation}", representation,
                      make_pipeline(StandardScaler(), TweedieRegressor(power=1.5, alpha=2,
                                                                       max_iter=1000))),
        ))
    return models


def training_weights(train, old_weight):
    current = train["season"].eq("2526")
    if old_weight == 0 and train.loc[current, "target_date"].nunique() < 2:
        return np.ones(len(train))
    return np.where(current, 1.0, old_weight)


def fit(candidate, train, old_weight, horizon):
    weights = training_weights(train, old_weight)
    keep = weights > 0
    data = train.loc[keep]
    weights = weights[keep]
    target = data["yield_g_m2"].to_numpy()
    estimator = clone(candidate.estimator)
    weight_parameter = "sample_weight"
    if isinstance(estimator, Pipeline):
        weight_parameter = f"{estimator.steps[-1][0]}__sample_weight"
    estimator.fit(features(data, candidate.representation),
                  np.log1p(target) if candidate.target_transform == "log1p" else target,
                  **{weight_parameter: weights})
    return {
        "candidate": candidate.name, "representation": candidate.representation,
        "target_transform": candidate.target_transform, "estimator": estimator,
        "horizon_days": horizon, "old_season_weight": old_weight,
        "training_counts": data["season"].value_counts().to_dict(),
        "latest_training_harvest": data["target_date"].max().date().isoformat(),
        "reference_area_m2": AREA_M2, "output_unit": "g/m^2",
    }


def predict(bundle, frame):
    result = bundle["estimator"].predict(features(frame, bundle["representation"]))
    if bundle["target_transform"] == "log1p":
        result = np.expm1(result)
    return result.clip(min=0)


def weighted_median(train, old_weight):
    order = np.argsort(train["yield_g_m2"].to_numpy())
    target = train["yield_g_m2"].to_numpy()[order]
    weights = training_weights(train, old_weight)[order]
    midpoint = weights.sum() / 2
    accumulated = weights.cumsum()
    lower = np.searchsorted(accumulated, midpoint, side="left")
    upper = np.searchsorted(accumulated, midpoint, side="right")
    return float((target[lower] + target[upper]) / 2)
