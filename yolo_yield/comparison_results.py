"""Read the research comparison used by the report and the meeting slides."""

import json
from pathlib import Path

import pandas as pd


class Comparison:
    def __init__(self, analysis: Path):
        self.analysis = analysis
        self.outputs = analysis / "algorithm_comparison"
        self.info = json.loads((self.outputs / "selection.json").read_text())
        self.ranking = self.read("ranking")
        self.by_lead = self.read("comparison_by_lead")
        self.predictions = self.read("late_test_predictions", parse_dates=["target_date"])
        self.roundness = pd.read_csv(analysis / "roundness_paired_intervals.csv")

    def read(self, name, **kwargs):
        return pd.read_csv(self.outputs / f"{name}.csv", **kwargs)

    @property
    def proposed(self):
        return self.info["proposed_method"]

    @property
    def strongest_test(self):
        return self.ranking.sort_values(["test_mae_g_m2", "model"]).iloc[0]["model"]

    @property
    def picked(self):
        return self.ranking.set_index("model").loc[self.proposed]

    @property
    def roundness_wins(self):
        return int(self.roundness["delta_mae_g_m2"].lt(0).sum())

    @property
    def roundness_delta(self):
        return self.roundness["delta_mae_g_m2"].median()

    def daily(self, rival):
        cols = ["horizon_days", "target_date"]
        chosen = self.predictions[self.predictions["model"].eq(self.proposed)].groupby(cols)[
            ["yield_g_m2", "prediction_g_m2"]
        ].mean().rename(columns={"yield_g_m2": "Measured yield", "prediction_g_m2": self.proposed})
        if rival != self.proposed:
            test_rival = self.predictions[self.predictions["model"].eq(rival)]
            chosen[rival] = test_rival.groupby(cols)["prediction_g_m2"].mean()
        return chosen
