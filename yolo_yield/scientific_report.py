"""Generate the scientific report, comparison workbook, and meeting slides."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from openpyxl.styles import Alignment, Font, PatternFill

from .benchmark import BASELINES, HORIZONS, MODELS, PHASES
from .meeting_slides import build_slides

SCENARIOS = {
    "2324_to_2526": "2324 → 2526", "2526_to_2324": "2526 → 2324",
    "within_2324": "Within 2324", "within_2526": "Within 2526",
}
TITLE = "Strawberry yield prediction from YOLO counts"
STEM = "BerryYield_Scientific_Report_2026-12-02"
UNIT = "g/m²"
INK, BLUE, ORANGE = "#173552", "#2C648C", "#BD6928"
FEATURES = ["Canopy", "Roundness", "YOLO", "Canopy + roundness", "Canopy + YOLO",
            "YOLO + roundness", "All traits + YOLO", "YOLO + red"]


def fmt(value, digits=1):
    return "—" if pd.isna(value) else f"{value:,.{digits}f}"


def intfmt(value):
    return fmt(value, 0)


def frame(path, name):
    return pd.read_csv(path / f"{name}.csv", dtype={"season": str})


def theme_axes(ax):
    ax.grid(axis="y", color="#E3EAF0")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0, labelsize=8)


def save_fig(fig, folder, name):
    path = folder / f"{name}.png"
    fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def paired_roundness(ablation):
    matched = ablation[ablation["dataset"].eq("Matched traits") &
                       ~ablation["model"].isin(BASELINES)].copy()
    matched["delta"] = matched["YOLO + roundness"] - matched["YOLO"]
    grouped = matched.groupby(["scenario", "horizon_days"], as_index=False).agg(
        comparisons=("delta", "size"), median_delta=("delta", "median"),
        better=("delta", lambda d: int(d.lt(0).sum())))
    return matched, grouped


def make_figures(analysis, folder, raw, ablation, primary, phases):
    folder.mkdir(parents=True, exist_ok=True)
    figs = {}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.55), width_ratios=[.92, 1.5], layout="constrained")
    yields = frame(analysis, "harvest_yields")
    counts = frame(analysis, "yolo_observations").query("qc == 'valid'")
    axes[0].boxplot([yields.loc[yields["season"].eq(s), "yield_g_m2"].dropna()
                     for s in ("2324", "2526")], labels=["2324", "2526"],
                    showfliers=False, medianprops={"color": ORANGE})
    axes[0].set_title("Measured harvest yield", loc="left", fontsize=10, fontweight="bold")
    axes[0].set_ylabel(UNIT, fontsize=9)
    for season, offset, color in (("2324", -.17, BLUE), ("2526", .17, ORANGE)):
        values = counts[counts["season"].eq(season)][[f"{c}_m2" for c in ("FL","G","W","P","R")]]
        axes[1].bar(np.arange(5) + offset, values.mean(), width=.33, label=season, color=color)
    axes[1].set_xticks(np.arange(5), ["FL","G","W","P","R"])
    axes[1].set_title("Mean YOLO stage counts", loc="left", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Detections per m²", fontsize=9)
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        theme_axes(ax)
    figs["distributions"] = save_fig(fig, folder, "figure_1_distributions")

    association = frame(analysis, "yield_associations")
    simple = association[association["dataset"].eq("YOLO available")]
    fig, axes = plt.subplots(1, 3, figsize=(8.3, 2.45), sharey=True, layout="constrained")
    for h, ax in zip(HORIZONS, axes):
        values = simple[simple["horizon_days"].eq(h)].pivot(index="feature", columns="season",
                                                          values="pearson_r").reindex(["FL","G","W","P","R"])
        for season, offset, color in (("2324", -.16, BLUE), ("2526", .16, ORANGE)):
            ax.bar(np.arange(5) + offset, values[season], width=.30, label=season, color=color)
        ax.axhline(0, c=INK, linewidth=.6)
        ax.set_title(f"{h} days", loc="left", fontsize=10, fontweight="bold")
        ax.set_xticks(np.arange(5), values.index)
        theme_axes(ax)
    axes[0].set_ylabel("Pearson r", fontsize=9)
    axes[-1].legend(frameon=False, fontsize=8)
    figs["associations"] = save_fig(fig, folder, "figure_2_yield_associations")

    raw = raw[raw["dataset"].eq("Matched traits") & raw["model"].eq("Random forest")
              & raw["scenario"].isin(SCENARIOS) & raw["horizon_days"].eq(7)]
    fig, ax = plt.subplots(figsize=(8.5, 2.65), layout="constrained")
    vals = raw.pivot(index="feature_set", columns="scenario", values="mae_g_m2").reindex(FEATURES)
    image = ax.imshow(vals[list(SCENARIOS)].T, aspect="auto", cmap="Blues")
    ax.set_yticks(np.arange(len(SCENARIOS)), list(SCENARIOS.values()), fontsize=8)
    ax.set_xticks(np.arange(len(FEATURES)), ["Canopy","Roundness","YOLO","Canopy +\nroundness",
                    "Canopy +\nYOLO","YOLO +\nroundness","All traits +\nYOLO","YOLO + red"], fontsize=7)
    for row, series in enumerate(vals[list(SCENARIOS)].T.to_numpy()):
        for col, value in enumerate(series):
            ax.text(col, row, fmt(value, 0), ha="center", va="center", fontsize=8,
                    color="white" if value > 105 else INK)
    fig.colorbar(image, ax=ax, shrink=.76, label=f"MAE ({UNIT})")
    figs["features"] = save_fig(fig, folder, "figure_3_feature_ablation")

    _, grouped = paired_roundness(ablation)
    fig, ax = plt.subplots(figsize=(8.3, 2.7), layout="constrained")
    for offset, h, color in zip((-.23, 0, .23), HORIZONS, (BLUE, "#509276", ORANGE)):
        g = grouped[grouped["horizon_days"].eq(h)].set_index("scenario").reindex(SCENARIOS)
        ax.bar(np.arange(4) + offset, g["median_delta"], width=.2, label=f"{h} days", color=color)
    ax.axhline(0, c=INK, linewidth=.7)
    ax.set_xticks(np.arange(4), list(SCENARIOS.values()))
    ax.set_ylabel(f"Median paired ΔMAE ({UNIT})", fontsize=9)
    ax.legend(ncol=3, frameon=False, fontsize=8)
    theme_axes(ax)
    figs["roundness"] = save_fig(fig, folder, "figure_4_roundness")

    chosen = primary[primary["model"].isin(["Lag random forest", "LSTM", "Train median"])]
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 2.6), sharey=True, layout="constrained")
    for ax, setting in zip(axes, ("2324_to_2526", "within_2526")):
        subset = chosen[chosen["scenario"].eq(setting)]
        for model, color in zip(["Lag random forest", "LSTM", "Train median"], [BLUE, ORANGE, "#687B83"]):
            group = subset[subset["model"].eq(model)].sort_values("horizon_days")
            ax.plot(group["horizon_days"], group["mae_g_m2"], marker="o", lw=1.5,
                    label=model, color=color)
        ax.set_xticks(HORIZONS)
        ax.set_title(SCENARIOS[setting], loc="left", fontsize=10, fontweight="bold")
        ax.set_xlabel("Forecast lead (days)", fontsize=8)
        theme_axes(ax)
    axes[0].set_ylabel(f"MAE ({UNIT})", fontsize=9)
    axes[-1].legend(frameon=False, fontsize=7)
    figs["horizons"] = save_fig(fig, folder, "figure_5_horizon_comparison")

    held = pd.read_csv(analysis / "deployment/holdout_predictions.csv")
    fig, axes = plt.subplots(1, 3, figsize=(8.3, 2.52), sharey=True, layout="constrained")
    for h, ax in zip(HORIZONS, axes):
        daily = held[held["horizon_days"].eq(h)].groupby("target_date")[
            ["yield_g_m2","prediction_g_m2","baseline_g_m2"]].mean()
        for col, label, color in zip(daily.columns, ["Observed", "YOLO", "Baseline"], [INK, ORANGE, "#8D99A0"]):
            ax.plot(range(len(daily)), daily[col], marker="o", label=label, color=color, lw=1.4)
        ax.set_xticks(range(len(daily)), [d[5:] for d in daily.index])
        ax.set_title(f"{h} days", loc="left", fontsize=10, fontweight="bold")
        theme_axes(ax)
    axes[0].set_ylabel(f"Mean yield ({UNIT})", fontsize=9)
    axes[-1].legend(frameon=False, fontsize=7)
    figs["calibration"] = save_fig(fig, folder, "figure_6_holdout_date_means")

    subset = phases[phases["scenario"].eq("2324_to_2526") &
                    phases["model"].isin(["Lag random forest", "LSTM", "Train median"])]
    fig, axes = plt.subplots(1, 3, figsize=(8.3, 2.35), sharey=True, layout="constrained")
    for h, ax in zip(HORIZONS, axes):
        p = subset[subset["horizon_days"].eq(h)].pivot(index="phase", columns="model",
                                                      values="mae_g_m2").reindex(PHASES)
        for model, color in zip(["Lag random forest", "LSTM", "Train median"], [BLUE, ORANGE, "#687B83"]):
            ax.plot(range(3), p[model], marker="o", color=color, label=model, lw=1.4)
        ax.set_xticks(range(3), PHASES)
        ax.set_title(f"{h} days", loc="left", fontsize=10, fontweight="bold")
        theme_axes(ax)
    axes[0].set_ylabel(f"MAE ({UNIT})", fontsize=9)
    axes[-1].legend(frameon=False, fontsize=7)
    figs["phases"] = save_fig(fig, folder, "figure_7_harvest_phases")
    return figs


class Report:
    def __init__(self, template):
        self.doc = Document(template)
        body = self.doc.element.body
        for child in list(body)[5:]:
            if child.tag != qn("w:sectPr"):
                body.remove(child)
        references = set(body.xpath(".//@r:embed") + body.xpath(".//@r:id"))
        for rid, rel in list(self.doc.part.rels.items()):
            if rel.reltype.endswith(("/image", "/hyperlink", "/comments", "/commentsExtended")) and rid not in references:
                self.doc.part.drop_rel(rid)
        self.doc.core_properties.title = TITLE
        self.doc.core_properties.author = "Jing"
        self.doc.core_properties.subject = "Area-normalized strawberry yield forecasting"
        self.doc.core_properties.comments = ""
        self.doc.styles["Body Text"].font.name = "Times New Roman"
        self.doc.styles["Body Text"].font.size = Pt(10.5)
        self.doc.styles["Body Text"].paragraph_format.space_after = Pt(5)
        self.doc.styles["Heading 2"].paragraph_format.space_before = Pt(10)
        cover = self.doc.tables[0]
        for row, text in enumerate(("Real-time Automated Strawberry Yield Prediction System",
                                    "2023–24 and 2025–26 data, December 2026 reanalysis",
                                    "Jing", "December 2, 2026")):
            p = cover.cell(row, 1).paragraphs[0]
            if p.runs:
                p.runs[0].text = text
                for run in p.runs[1:]:
                    run.text = ""
            else:
                p.add_run(text)

    def page(self, title):
        self.doc.add_page_break()
        self.heading(title)

    def heading(self, value):
        p = self.doc.add_heading(value, 2)
        for run in p.runs:
            run.font.name = "Times New Roman"
            run.font.size = Pt(13)
            run.font.color.rgb = RGBColor.from_string(INK[1:])
        return p

    def body(self, value):
        return self.doc.add_paragraph(value, style="Body Text")

    def caption(self, value):
        p = self.body(value)
        for run in p.runs:
            run.italic = True
            run.font.size = Pt(9)
        return p

    def figure(self, path, caption, width=6.3):
        self.doc.add_picture(str(path), width=Inches(width))
        p = self.doc.paragraphs[-1]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(2)
        self.caption(caption)

    def table(self, headers, rows, sizes=None, font=9):
        t = self.doc.add_table(rows=1, cols=len(headers))
        t.autofit = False
        if sizes:
            for col, width in zip(t.columns, sizes):
                col.width = Inches(width)
        for index, values in enumerate([headers, *rows]):
            row = t.rows[0] if not index else t.add_row()
            properties = row._tr.get_or_add_trPr()
            properties.append(OxmlElement("w:cantSplit"))
            if not index:
                properties.append(OxmlElement("w:tblHeader"))
            for ci, (cell, value) in enumerate(zip(row.cells, values)):
                if sizes:
                    cell.width = Inches(sizes[ci])
                shade = OxmlElement("w:shd")
                shade.set(qn("w:fill"), "DDE9F2" if not index else ("F1F5F8" if index % 2 else "FFFFFF"))
                cell._tc.get_or_add_tcPr().append(shade)
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.line_spacing = 1.0
                run = p.add_run(str(value))
                run.font.name, run.font.size = "Times New Roman", Pt(font)
                run.bold = not index
        self.doc.add_paragraph().paragraph_format.space_after = Pt(0)


def best_cells(primary, h):
    result = []
    part = primary[primary["horizon_days"].eq(h)]
    for s in SCENARIOS:
        g = part[part["scenario"].eq(s)].sort_values("mae_g_m2")
        if len(g):
            r = g.iloc[0]
            result.append(f"{SCENARIOS[s]} · {r['model']} ({fmt(r['mae_g_m2'])})")
    return "  |  ".join(result)


def model_matrix(data, value, column, names):
    return data.pivot(index="model", columns=column, values=value).reindex(index=MODELS, columns=names)


def matrix_rows(p):
    return [(model, *(fmt(v) for v in row)) for model, row in p.iterrows()]


def report(template, destination, analysis, figs, raw, primary, phases, ablation, deployment):
    r = Report(template)
    audit = json.loads((analysis / "benchmark_audit.json").read_text())
    ranks = frame(analysis, "rankings")
    no_traits = ranks[ranks["dataset"].eq("YOLO available")].iloc[0]
    all_traits = ranks[ranks["dataset"].eq("Matched traits")].iloc[0]
    roundness, round_groups = paired_roundness(ablation)
    overall_delta = roundness["delta"].median()
    wins = roundness["delta"].lt(0).sum()
    r.heading(TITLE)
    r.body("Scientific benchmark of area-normalized strawberry harvest forecasts in the 2023–24 (2324) and 2025–26 (2526) seasons.")
    r.heading("Abstract and main findings")
    r.body(f"Purpose. Predict the mass of a single future harvest at 7, 14, or 21 days using YOLO fruit stage counts. "
           f"The benchmark includes 16 predictive models and three baselines. It reproduces the four transfer and "
           f"within-season settings and both harvest-period analyses from the November report.")
    r.body(f"Results. {no_traits['model']} with {no_traits['feature_set']} had the lowest mean descriptive MAE rank "
           f"among 32 count-only model–input combinations ({fmt(no_traits['mean_mae_rank'], 2)} over "
           f"{no_traits['settings']} eligible settings). Adding roundness lowered MAE in {wins} of "
           f"{len(roundness)} matched model–setting comparisons. Median change was "
           f"{overall_delta:+.2f} {UNIT}.")
    better = deployment["mae_g_m2"].lt(deployment["baseline_mae_g_m2"])
    r.body(f"Forecast selection. Rolling development validation selected three count-only specifications. "
           f"Their late-2526 MAE was lower than the training median at {int(better.sum())} of three leads. "
           "Only two forecast origins contribute to each late-season estimate.")
    r.caption("Keywords. strawberry phenotyping, YOLO, canopy roundness, temporal validation, transfer learning, harvest yield.")

    r.page("1. Data and measurement")
    r.body("2324 counts and 2324 harvest weights come from the season’s consolidated detector summaries. "
           "The 2526 five-stage counts come from the RGB YOLO recount. The 2526 workbook supplies only recorded "
           "harvest masses. The stage codes are FL (flower), G (green), W (white), P (pink), and R (red).")
    r.body("The reference area is 2 m² for 2324 and 1 m² for 2526. Each 2324 mass and stage count was "
           "divided by two. Each 2526 value was used directly. The yield target is g/m² per measured harvest. "
           "YOLO counts are detections per reference m². The area convention follows the stated 2:1 field design. "
           "Independent plot-level area measurements were unavailable in the input files.")
    r.body("Two 2324 rows with incomplete detector counts were excluded. The 2526 scan on February 23 "
           "was flagged for duplicate tracking because the median was 47 tracked plants for a 10-plant plot. "
           "The January 12 partial visit contributed 24 valid plot-scans. Recorded zero masses remain in the labels.")
    samples = pd.read_csv(analysis / "samples_yolo.csv.gz", dtype={"season": str})
    records = frame(analysis, "harvest_yields")
    rows = []
    for s in ("2324", "2526"):
        group = records[records["season"].eq(s)]["yield_g_m2"].dropna()
        rows.append((s, audit["available_scans"][s], len(group), int(group.eq(0).sum()),
                     fmt(group.mean()), fmt(group.median())))
    r.caption("Table 1. Available detector observations and observed yield density.")
    r.table(("Season","Valid scans","Harvest labels","Zero labels",f"Mean ({UNIT})",f"Median ({UNIT})"), rows)
    r.body("Canopy size is the summed mask area in image pixels divided by the reference area. "
           "Roundness is the dimensionless plot mean of individual mask circularities, 4πA/P², using the full "
           "contour perimeter. Changes in camera scale, viewing angle, mask quality, and track retention affect "
           "these traits. Neither plant-track count nor canopy traits enter the count-only forecasts.")
    r.figure(figs["distributions"], "Figure 1. Harvest yield and YOLO count distributions by season. "
             "The boxplot omits outlier points for legibility.")

    r.page("2. Feature distributions and associations")
    r.body("The area-normalized count distributions remain season dependent. Pearson and Spearman correlations "
           "were computed against the paired future harvest at each lead. These are descriptive associations "
           "over plot–harvest pairs that share dates.")
    r.figure(figs["associations"], "Figure 2. Pearson correlation between current detections and future observed yield. "
             "Each panel uses the samples available at that lead.")
    associations = frame(analysis, "yield_associations")
    corr = associations[associations["dataset"].eq("Matched traits")]
    corr_pivot = corr.pivot(index="feature", columns=["season","horizon_days"], values="pearson_r")
    columns = [(s, h) for s in ("2324","2526") for h in HORIZONS]
    table = corr_pivot.reindex(index=["FL","G","W","P","R","canopy_pixels","roundness"], columns=columns)
    r.caption("Table 2. Pearson r on matched scans. Both Pearson and Spearman coefficients are available in the workbook.")
    r.table(("Feature", *(f"{s} · {h} d" for s,h in columns)),
            [(str(name).replace("canopy_pixels","Canopy size").title() if len(name)>2 else name,
              *(fmt(v, 2) for v in values)) for name, values in table.iterrows()])
    r.body("Input-range diagnostics compare the test season to the min–max range of the training season. "
           "The workbook reports coverage in both directions. Different harvest-date coverage and visible "
           "fruit fractions can contribute to differences between seasons.")

    r.page("3. Forecast protocol and model families")
    r.body("For each scan and plot, the nearest observed future harvest to the requested lead was used within "
           "±2 days. Ties use the earlier harvest. Temporal inputs contain the current scan and up to two "
           "earlier valid scans. Short histories are left-padded with the earliest observation. Scans can be "
           "unevenly spaced. All candidate models use the same test IDs within a setting.")
    r.caption("Table 3. Observed scan–harvest pairs and distinct target dates (pairs / dates).")
    rows = []
    for s, g in samples.groupby("season"):
        rows.append((s, *(f"{len(p)} / {p['target_date'].nunique()}"
                         for h in HORIZONS for p in [g[g["horizon_days"].eq(h)]])))
    r.table(("Season","7 days","14 days","21 days"), rows)
    r.body("Both whole-season transfer directions were evaluated. The 2526 → 2324 direction is retrospective. "
           "Within-season fits expand by scan date, require two preceding harvest dates, and use only labels "
           "strictly earlier than the forecast origin. The 2324 three-week within-season fold is unavailable.")
    r.caption("Table 4. Benchmark methods. Models were fitted afresh for every eligible fold.")
    r.table(("Family","Methods"),
            [("Baselines","Zero, training mean, training median"),
             ("Current-scan regression","OLS, quadratic OLS, spline ridge, SVR, Huber, Tweedie"),
             ("Current-scan trees","Random forest, gradient boosting, Extra trees, absolute-loss boosting"),
             ("Lagged tabular","Lag OLS, lag ridge, lag random forest"),
             ("Deep temporal","RNN, LSTM, Transformer")], [2.0,4.5], font=10)
    r.body("The neural methods use three seeds (42, 123, 2026), 80 epochs, full-batch AdamW, and scales fitted "
           "on training data. The reported forecast is the mean of three nonnegative seed predictions. "
           "The benchmark uses MAE as its principal error metric. RMSE, signed bias, and R² are available "
           "for every fit group. Uncertainty estimates resample target harvest dates for paired MAE versus the median.")

    for i, h in enumerate(HORIZONS, 1):
        r.page(f"4.{i} Overall model results at {h} days")
        part = primary[primary["horizon_days"].eq(h)]
        r.body(f"The full set of available YOLO FL/G/W/P samples was used. Table {4+i} reports MAE in {UNIT}. "
               "The transfer and within-season settings assess different forecast problems. Observed winners are descriptive.")
        r.caption(f"Table {4+i}. All 16 predictive models and three baselines at the {h}-day lead.")
        matrix = model_matrix(part, "mae_g_m2", "scenario", list(SCENARIOS))
        r.table(("Model", *SCENARIOS.values()), matrix_rows(matrix), [1.9,1.15,1.15,1.15,1.15], 9.4)
        r.body("Lowest observed MAE. " + best_cells(primary, h) + ".")
        support = part[part["model"].eq("Train median")].set_index("scenario")
        r.body("Test support (pairs / harvest dates). " + "  |  ".join(
            f"{SCENARIOS[s]}: {int(support.loc[s,'n'])}/{int(support.loc[s,'harvest_dates'])}"
            for s in SCENARIOS if s in support.index) + ".")
        if h == 21:
            r.figure(figs["horizons"], "Figure 3. Horizon comparison for two temporal models and the median baseline.", 6.1)

    r.page("5. Matched feature ablations and roundness")
    r.body("The historical six feature sets were rerun on joint complete observations. The grid adds "
           "YOLO plus roundness and YOLO plus red fruit. The count-only ranking above uses the best available "
           "YOLO data. Trait ablations keep the model, training fold, and test plot–harvest IDs fixed.")
    r.figure(figs["features"], "Figure 4. Fixed random forest at 7 days across eight matched feature sets. "
             f"Cells report MAE in {UNIT}.")
    r.figure(figs["roundness"], "Figure 5. Median matched change in MAE across 16 learned models when adding "
             "roundness. Negative values favor adding roundness.")
    r.body(f"Roundness lowered MAE in {wins}/{len(roundness)} matched comparisons, with a median paired "
           f"change of {overall_delta:+.2f} {UNIT}. The top descriptive combination across all eight inputs "
           f"was {all_traits['model']} with {all_traits['feature_set']} "
           f"(mean rank {fmt(all_traits['mean_mae_rank'],2)}). These ranks reuse evaluation dates.")

    r.page("5.1 With and without roundness")
    r.caption("Table 8. Matched model comparisons with YOLO inputs held fixed. ΔMAE is the error with roundness "
              "minus the error without roundness. Negative favors the added feature.")
    rows = []
    for row in round_groups.itertuples():
        rows.append((SCENARIOS[row.scenario], f"{row.horizon_days} d",
                     f"{row.better}/{row.comparisons}", f"{row.median_delta:+.2f}"))
    r.table(("Setting","Lead","Lower MAE with roundness",f"Median ΔMAE ({UNIT})"),
            rows, [2.2,.7,1.8,1.8])
    intervals = frame(analysis, "roundness_paired_intervals")
    fixed = intervals[intervals["scenario"].eq("2324_to_2526") &
                      intervals["model"].eq("Lag random forest")]
    r.caption("Lag random forest transfer on identical pairs. The 95% interval resamples harvest dates.")
    r.table(("Lead","YOLO","YOLO + roundness","ΔMAE","95% interval"),
            [(f"{d.horizon_days} d",fmt(d.yolo_mae_g_m2,2),fmt(d.roundness_mae_g_m2,2),
              f"{d.delta_mae_g_m2:+.2f}",f"[{d.interval_low:+.2f}, {d.interval_high:+.2f}]")
             for d in fixed.itertuples()], [0.7,1.15,1.55,1.3,1.8])
    red = ablation[ablation["dataset"].eq("YOLO available") & ~ablation["model"].isin(BASELINES)]
    delta = red["YOLO + red"] - red["YOLO"]
    r.body(f"Red-fruit ablation. Including mature red detections lowered MAE in "
           f"{delta.lt(0).sum()}/{len(delta)} model–setting comparisons. Its median paired change was "
           f"{delta.median():+.2f} {UNIT}. Tabulated results cover each model and lead.")
    r.body("The number of tested combinations is larger than the number of independent harvest dates. "
           "Counts of model wins summarize the direction of effect across methods and overlapping test sets.")

    r.page("6. Harvest periods and quality sensitivity")
    r.body("Early, middle, and late use ordered thirds of the observed harvest dates within a season. "
           "The same overall-fitted model was scored in each period. Separate transfer experiments fitted "
           "only the analogous period from the source season and scored the same target pairs as the overall fit.")
    r.figure(figs["phases"], "Figure 6. Early, middle, and late errors for selected benchmark methods under "
             "2324 → 2526 transfer. Appendix A gives all method values.")
    phase_fit = frame(analysis, "matched_phase_training")
    phase_fit = phase_fit[phase_fit["dataset"].eq("YOLO available") & phase_fit["feature_set"].eq("YOLO")
                          & ~phase_fit["model"].isin(BASELINES)]
    phase_rows = []
    for (scenario, h), group in phase_fit.groupby(["scenario","horizon_days"]):
        phase_rows.append((SCENARIOS[scenario.removeprefix("phase_")], f"{h} d",
                           group["phase"].nunique(), f"{group['delta_mae_g_m2'].lt(0).sum()}/{len(group)}",
                           f"{group['delta_mae_g_m2'].median():+.2f}"))
    r.caption("Table 9. Phase-specific fits versus overall fits, evaluated on identical target pairs. "
              "Negative ΔMAE favors the phase-specific fit.")
    r.table(("Setting","Lead","Periods","Lower phase MAE",f"Median ΔMAE ({UNIT})"), phase_rows)
    within_phase = phase_fit[phase_fit["scenario"].str.contains("within_")]
    if within_phase.empty:
        r.body("Within-season phase-specific fits had insufficient earlier same-period harvest dates.")
    qc = raw[raw["dataset"].eq("QC sensitivity") & raw["model"].eq("Lag ridge")]
    rows = [(f"{h} d", *(f"{fmt(q.iloc[0]['mae_g_m2'])} / {intfmt(q.iloc[0]['n'])}"
                         for variant in ("Primary QC","Reinclude February 23","Exclude partial January 12")
                         for q in [qc[qc["horizon_days"].eq(h) & qc["scenario"].eq(variant)]]))
            for h in HORIZONS]
    r.caption(f"Table 10. 2324 → 2526 lag ridge QC sensitivity, shown as MAE ({UNIT}) / test pairs.")
    r.table(("Lead","Primary QC","Retain Feb 23","Drop Jan 12"), rows)
    r.body("QC variants change target-date coverage. The workbook also reports median, lag random forest "
           "and Extra trees results for all QC variants.")

    r.page("7. Model selection and interpretation")
    nconfigs = int(deployment["configuration_count"].min())
    r.body(f"Separately from descriptive ranking, {nconfigs} count-only model, feature, and training "
           "configurations per horizon were compared using rolling validation in 2526. Each fit uses "
           "earlier completed harvests. Development labels end before February 9, 2026. The selected "
           "specifications were frozen and evaluated on the February 9 and 16 origins. The median "
           "comparator was selected using the same training-only validation period.")
    r.caption(f"Table 11. Selected models and late-2526 errors. MAE and RMSE are in {UNIT}.")
    r.table(("Lead","Selected model","2324 weight","MAE model / median","RMSE model / median","R²"),
            [(f"{d.horizon_days} d", d.model, d.training.removeprefix("2324 weight "),
              f"{d.mae_g_m2:.1f} / {d.baseline_mae_g_m2:.1f}",
              f"{d.rmse_g_m2:.1f} / {d.baseline_rmse_g_m2:.1f}", f"{d.r2:.2f}")
             for d in deployment.itertuples()], [.5,1.6,1.0,1.35,1.35,.7])
    r.figure(figs["calibration"], "Figure 7. Observed and predicted mean yield by target date in the late-2526 holdout.")
    r.body("The frozen forecasts use 80 pairs from two harvest dates per lead. Shared plots and dates limit "
           "generalization. The 2526 evaluation dates have also appeared in earlier benchmark reports. "
           "This is a time-separated re-evaluation of the existing seasons. A future season is needed to "
           "estimate performance after architecture selection on previously analyzed data.")
    r.body("The final inference artifacts refit each chosen count-only specification using all eligible labels "
           "under its selected weighting policy. Coefficients and model rankings depend on the reference-area "
           "convention, detector consistency, and the amount of usable recent-season data.")

    for s, name in SCENARIOS.items():
        r.page(f"Appendix A. Harvest-period results · {name}")
        r.body(f"Each cell shows early / middle / late MAE in {UNIT} for the overall-fitted model. "
               "A dash marks unavailable test support.")
        grid = phases[phases["scenario"].eq(s)].pivot(index="model", columns=["horizon_days","phase"],
                                                      values="mae_g_m2")
        columns = [(h, phase) for h in HORIZONS for phase in PHASES]
        grid = grid.reindex(index=MODELS, columns=columns)
        rows = [(name, *(" / ".join(fmt(v) for v in values[j:j+3]) for j in (0,3,6)))
                for name, values in grid.iterrows()]
        r.table(("Model","7 days","14 days","21 days"), rows, [1.7,1.6,1.6,1.6], 9.3)
    r.page("Appendix B. November 25 replication")
    r.body("The November 25 count-only benchmark is reproduced using its 11 fixed configurations "
           "and chronological 2324 model selection before testing on the entire 2526 season. "
           "The 21-day model uses the training median when 2324 has insufficient validation dates.")
    cold = frame(analysis, "november_protocol/cold_start_selection")
    r.table(("Lead","Selected","Transfer MAE","Median MAE","Test pairs"),
            [(f"{d.horizon_days} d",d.model,fmt(d.mae_g_m2,2),fmt(d.median_transfer_mae_g_m2,2),d.n)
             for d in cold.itertuples()], [0.7,2.2,1.2,1.25,1.15])
    r.body("The companion workbook gives the individual November 25 configurations, their "
           "repeat comparison with roundness on the same test pairs, and the detector-QC and red-fruit "
           "sensitivity analyses.")
    r.page("Appendix C. Reproducibility and full results")
    r.body("The accompanying workbook contains every model × input × setting × horizon result, "
           "early/middle/late errors, phase-specific comparisons, transfer and within-season results on "
           "shared test IDs, red and roundness ablations, seed variation, and date-clustered uncertainty.")
    r.body("The release folder contains the normalized detector observations and harvest labels, forecast "
           "samples, individual predictions, fit IDs, train/test membership, source hashes, model settings, "
           "selected inference bundles, and complete plots. See the repository forecast guide for commands.")
    r.body(f"Benchmark totals. {audit['fit_batches']:,} fit batches, {audit['prediction_rows']:,} scored "
           f"predictions, and {audit['seed_prediction_rows']:,} neural seed predictions.")
    r.doc.save(destination)


def workbook(analysis, path, roundness):
    files = {
        "Overall": "benchmark_metrics", "Harvest phases": "harvest_phase_metrics", "By date": "date_metrics",
        "Phase fitted vs pooled": "matched_phase_training", "Transfer vs within": "matched_transfer_within",
        "Feature ablations": "feature_ablations", "Rankings": "rankings", "Neural seeds": "seed_metrics",
        "Bootstrap vs median": "bootstrap_vs_median", "Sample support": "sample_coverage",
        "Phase calendar": "phase_dates", "Missing fits": "unavailable", "Yield associations": "yield_associations",
        "Input shift": "input_shift", "Counts distribution": "count_distributions",
        "Yield distribution": "yield_distributions", "Deployment": "deployment/metrics",
        "Deployment rankings": "deployment/rankings", "Deployment test pairs": "deployment/holdout_predictions",
        "Roundness intervals": "roundness_paired_intervals",
        "November 25 models": "november_protocol/metrics", "November 25 selection": "november_protocol/cold_start_selection",
        "November 25 sensitivity": "november_protocol/sensitivity",
        "November 25 bootstrap": "november_protocol/bootstrap_vs_median",
    }
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        roundness.to_excel(writer, sheet_name="Roundness matched", index=False)
        for sheet, name in files.items():
            frame(analysis, name).to_excel(writer, sheet_name=sheet, index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "B2"
            sheet.auto_filter.ref = sheet.dimensions
            for cells in sheet.columns:
                first = cells[0]
                first.font = Font(bold=True, color="FFFFFF")
                first.fill = PatternFill("solid", fgColor="2C648C")
                first.alignment = Alignment(vertical="center")
                length = max(len(str(c.value or "")) for c in cells[:100])
                sheet.column_dimensions[first.column_letter].width = min(40, max(12, length + 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--word-template", type=Path, required=True)
    parser.add_argument("--slides-template", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = frame(args.analysis, "benchmark_metrics")
    phase = frame(args.analysis, "harvest_phase_metrics")
    primary = raw[raw["dataset"].eq("YOLO available") & raw["feature_set"].eq("YOLO")
                  & raw["scenario"].isin(SCENARIOS)]
    phases = phase[phase["dataset"].eq("YOLO available") & phase["feature_set"].eq("YOLO")
                   & phase["scenario"].isin(SCENARIOS)]
    ablation = frame(args.analysis, "feature_ablations")
    deployment = frame(args.analysis, "deployment/metrics")
    figures = make_figures(args.analysis, args.out / "figures", raw, ablation, primary, phases)
    report(args.word_template, args.out / f"{STEM}.docx", args.analysis, figures, raw,
           primary, phases, ablation, deployment)
    matched, _ = paired_roundness(ablation)
    workbook(args.analysis, args.out / "BerryYield_Full_Model_Comparison_2026-12-02.xlsx", matched)
    ranks = frame(args.analysis, "rankings")
    build_slides(args.slides_template, args.out / "BerryYield_Meeting_2026-12-02.pptx",
                 primary, ranks, deployment, matched)


if __name__ == "__main__":
    main()
