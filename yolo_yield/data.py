"""Build area-normalized samples from the two seasons' detector and harvest files."""

from pathlib import Path

import numpy as np
import pandas as pd

from canopy_temporal_benchmark.load_2526_workbook import load_workbook_yields

ROOT = Path(__file__).resolve().parents[1]
AREA_M2 = {"2324": 2.0, "2526": 1.0}
STAGES = ("FL", "G", "W", "P", "R")
HORIZONS = (7, 14, 21)
KEY = ["season", "date", "plot"]
EXCLUDED_SCANS = {("2526", pd.Timestamp("2026-02-23"))}
COUNTS_2526 = Path("analysis/yolo_recount_2526/yolo_counts_2526.csv")
WORKBOOK_2526 = Path("check-in & data-col 2526.xlsx")


def load_sources(root=ROOT):
    counts, yields = [], []
    sources = sorted((root / "data/real_data/2324_GNV_processed").glob(
        "*/consolidated_summary_with_yield.csv"
    ))
    if not sources:
        raise FileNotFoundError("No 2324 YOLO summaries found")
    for path in sources:
        summary = pd.read_csv(path, index_col=0).T
        summary = summary.rename(columns=dict(zip(
            ("strawberry_flower", "strawberry_green", "strawberry_white",
             "strawberry_pink", "strawberry_red"), STAGES,
        )))
        summary["plot"] = summary.index.str.strip().str.upper()
        summary["season"] = "2324"
        summary["date"] = pd.to_datetime(path.parent.name, format="%y%m%d")
        summary["source"] = path.relative_to(root).as_posix()
        counts.append(summary[KEY + list(STAGES) + ["source"]].assign(status="complete"))
        yields.append(summary[KEY + ["Yield (g)", "source"]].rename(
            columns={"Yield (g)": "harvest_mass_g"}
        ))

    detected = pd.read_csv(root / COUNTS_2526, dtype={"season": str}, parse_dates=["date"])
    detected["plot"] = detected["plot"].str.upper()
    detected["source"] = COUNTS_2526.as_posix()
    counts.append(detected[KEY + list(STAGES) + ["status", "plant_count", "source"]])

    workbook, workbook_qc = load_workbook_yields(root / WORKBOOK_2526)
    workbook["plot"] = workbook["plot"].str.upper()
    workbook["source"] = (WORKBOOK_2526.as_posix() + ":" + workbook["source_sheet"]
                          + "!" + workbook["source_cell"])
    yields.append(workbook[KEY + ["yield_g", "source"]].rename(columns={"yield_g": "harvest_mass_g"}))
    harvests = pd.concat(yields, ignore_index=True)
    harvests["harvest_mass_g"] = pd.to_numeric(harvests["harvest_mass_g"], errors="raise")
    recorded = harvests["harvest_mass_g"].dropna()
    if harvests.duplicated(KEY).any() or not (np.isfinite(recorded) & recorded.ge(0)).all():
        raise ValueError("Harvest data contain duplicate keys or invalid masses")
    harvests["reference_area_m2"] = harvests["season"].map(AREA_M2)
    harvests["yield_g_m2"] = harvests["harvest_mass_g"] / harvests["reference_area_m2"]
    sources.extend((root / COUNTS_2526, root / WORKBOOK_2526))
    return pd.concat(counts, ignore_index=True), harvests, workbook_qc, sources


def prepare_counts(frame, stages=STAGES):
    required = set(KEY) | set(stages)
    if missing := required.difference(frame.columns):
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    counts = frame.copy()
    counts["season"] = counts["season"].astype(str).str.strip()
    counts["plot"] = counts["plot"].astype("string").str.strip().str.upper()
    counts["date"] = pd.to_datetime(counts["date"], format="%Y-%m-%d").dt.normalize()
    if (not counts["season"].isin(AREA_M2).all()
            or counts["plot"].isna().any() or counts["plot"].eq("").any()
            or counts["date"].isna().any() or counts.duplicated(KEY).any()):
        raise ValueError("Expected unique season/date/plot keys with season 2324 or 2526")
    values = counts[list(stages)].apply(pd.to_numeric, errors="raise")
    counts[list(stages)] = values
    counts["reference_area_m2"] = counts["season"].map(AREA_M2)
    counts[[f"{stage}_m2" for stage in stages]] = values.div(counts["reference_area_m2"], axis=0)
    valid = (np.isfinite(values) & values.ge(0)).all(axis=1)
    if "status" in counts:
        valid &= counts["status"].eq("complete")
    known_bad = pd.MultiIndex.from_frame(counts[["season", "date"]]).isin(EXCLUDED_SCANS)
    if "plant_count" in counts:
        tracks = pd.to_numeric(counts["plant_count"], errors="raise")
        median_tracks = tracks.groupby([counts["season"], counts["date"]]).transform("median")
        known_bad |= (counts["season"].eq("2526") & median_tracks.gt(20)).to_numpy()
    counts["qc"] = np.select(
        [known_bad, ~valid], ["excluded_duplicate_tracks", "incomplete_yolo_counts"], "valid"
    )
    return counts.sort_values(KEY).reset_index(drop=True)


def histories(counts, stages=STAGES, traits=()):
    for (season, plot), group in counts[counts["qc"].eq("valid")].groupby(["season", "plot"]):
        group = group.sort_values("date")
        values = group[[*(f"{stage}_m2" for stage in stages), *traits]].to_numpy()
        dates = group["date"].tolist()
        for i, date in enumerate(dates):
            start = max(0, i - 2)
            past = values[start:i + 1]
            padded = np.pad(past, ((3 - len(past), 0), (0, 0)), mode="edge")
            row = {
                "season": season, "plot": plot, "origin_date": date,
                "history_dates": "|".join(day.strftime("%Y-%m-%d") for day in dates[start:i + 1]),
                "history_count": len(past),
                "lag_days": (date - dates[start]).days,
            }
            row.update({f"{stage}_{step}": padded[step, j]
                        for step in range(3) for j, stage in enumerate((*stages, *traits))})
            yield row


def forecast_samples(counts, harvests):
    available = harvests.dropna(subset=["yield_g_m2"]).groupby(["season", "plot"])
    lookup = {key: group.sort_values("date") for key, group in available}
    rows = []
    for origin in histories(counts):
        measured = lookup.get((origin["season"], origin["plot"]))
        if measured is None:
            continue
        leads = (measured["date"] - origin["origin_date"]).dt.days
        for horizon in HORIZONS:
            distance = (leads - horizon).abs()
            candidates = distance[leads.gt(0) & distance.le(2)]
            if candidates.empty:
                continue
            target = measured.loc[candidates.idxmin()]
            sample_id = f"{origin['season']}_{origin['origin_date']:%Y%m%d}_{origin['plot']}_h{horizon}"
            rows.append({
                "sample_id": sample_id, **origin, "horizon_days": horizon,
                "target_date": target["date"], "actual_lead_days": int(leads.loc[target.name]),
                "yield_g_m2": target["yield_g_m2"], "harvest_mass_g": target["harvest_mass_g"],
                "reference_area_m2": target["reference_area_m2"],
            })
    return pd.DataFrame(rows).sort_values(["horizon_days", "origin_date", "plot"]).reset_index(drop=True)
