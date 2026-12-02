"""Read fixed validation results for the report and meeting slides."""

import json
from pathlib import Path

import pandas as pd


class FixedResults:
    def __init__(self, analysis: Path):
        self.output = analysis / "fixed_validation"
        self.info = json.loads((self.output / "audit.json").read_text())
        self.main = self.info["main_split"]
        self.metrics = self.read("metrics")
        self.paired = self.read("paired_mae")
        self.overall = self.read("paired_mae_overall")
        self.correlations = self.read("correlations")
        self.validation = self.overall[self.overall["split"].eq(self.main)]
        self.validation_corr = self.correlations[self.correlations["subset"].eq("Fixed validation 2526")]
        self.winner = self.info["proposed_model"]["name"]

    def read(self, name, **kwargs):
        return pd.read_csv(self.output / f"{name}.csv", **kwargs)

    @property
    def roundness_leads(self):
        return self.paired[self.paired["split"].eq(self.main) &
                           self.paired["model"].eq(self.winner)].sort_values("horizon_days")

    @property
    def best(self):
        return self.validation.set_index("model").loc[self.winner]

    def split_summary(self):
        rows = []
        for name, data in self.overall.groupby("split"):
            row = data[data["model"].eq(self.winner)].iloc[0].to_dict()
            row["models_improved"] = int(data["delta_mae_g_m2"].lt(0).sum())
            row["median_delta"] = data["delta_mae_g_m2"].median()
            rows.append(row)
        return pd.DataFrame(rows).set_index("split")
