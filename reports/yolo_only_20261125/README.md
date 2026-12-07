# November 25, 2026 YOLO yield and roundness study

This directory preserves the original analysis, inference, and report-building
scripts from the November 25 stage. This is the historical ten-plant-equivalent
protocol, not the area-normalized fixed-validation protocol published on
December 2. Use `yolo_yield/README.md` for the latter.

From the repository root, after installing the requirements and downloading the
companion dataset with `python scripts/download_data.py`:

```bash
python -m reports.yolo_only_20261125.run_study
python -m reports.yolo_only_20261125.roundness_comparison
```

The original generated artifacts, report documents, figures, and three selected
models are available at the [matching Hugging Face directory](https://huggingface.co/datasets/Sycamorers/BerryYield-2324-2526/tree/main/reports/yolo_only_20261125).
The original report-formatting scripts that reference a local Word or meeting
slide template are retained unchanged for provenance; the rendered deliverables
are archived separately and can be used without those local templates.
