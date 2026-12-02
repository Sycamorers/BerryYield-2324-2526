"""Read fixed validation results for the report and meeting slides."""

import json
from pathlib import Path

import pandas as pd

HORIZONS = (7, 14, 21)
YOLO = "YOLO only"
ROUNDNESS = "YOLO + roundness"
OTHER_SPLITS = {
    "January block": "January fixed block",
    "2324 to 2526": "2324 → 2526",
    "2526 to 2324": "2526 → 2324 (retrospective)",
}


class FixedResults:
    def __init__(self, analysis: Path):
        self.output = analysis / "fixed_validation"
        self.info = json.loads((self.output / "audit.json").read_text())
        self.main = self.info["main_split"]
        self.metrics = self.read("metrics")
        self.paired = self.read("paired_mae")
        self.correlations = self.read("correlations")
        self.validation = self.paired[self.paired["split"].eq(self.main)]
        self.validation_corr = self.correlations[self.correlations["subset"].eq("Fixed validation 2526")]
        self.winner = self.info["proposed_model"]["name"]

    def read(self, name, **kwargs):
        return pd.read_csv(self.output / f"{name}.csv", **kwargs)

    @property
    def roundness_leads(self):
        return self.validation[self.validation["model"].eq(self.winner)].sort_values("horizon_days")

    @property
    def validation_by_lead(self):
        columns = pd.MultiIndex.from_product([HORIZONS, (YOLO, ROUNDNESS)])
        scores = self.validation.pivot(index="model", columns="horizon_days", values=[YOLO, ROUNDNESS])
        names = [self.winner, *sorted(set(scores.index) - {self.winner})]
        return scores.swaplevel(axis=1).reindex(index=names, columns=columns)

    @property
    def roundness_by_split(self):
        return self.paired[self.paired["model"].eq(self.winner)].set_index(["split", "horizon_days"])
