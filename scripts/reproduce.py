"""Regenerate the demo's tables and sample upload from the repo root."""

import json
import os
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import app  # noqa: E402
from audit.data_generator import generate_dataset  # noqa: E402
from audit.fairlearn_compare import METRICS, comparison_markdown, run_comparison  # noqa: E402
from audit.real_data import ADULT_FULL_CSV, load_adult, load_adult_full  # noqa: E402
from scripts.acs_report import main as reproduce_acs_report  # noqa: E402
from scripts.calibration_report import main as reproduce_calibration_report  # noqa: E402
from scripts.fill_readme import main as fill_readme  # noqa: E402
from scripts.simulate_calibration import main as reproduce_calibration  # noqa: E402

RESULTS = ROOT / "results"


def write_text(name, content):
    (RESULTS / name).write_text(content, encoding="utf-8")
    print(f"results/{name}")


def write_json(name, content):
    with (RESULTS / name).open("w", encoding="utf-8") as handle:
        json.dump(content, handle, indent=1)
        handle.write("\n")
    print(f"results/{name}")


def _spread_cell(points):
    values = [point for point in points if point is not None]
    if not values:
        return "n/a"
    sd = f"{np.std(values, ddof=1):.3f}" if len(values) > 1 else "n/a"
    return f"{np.mean(values):.3f} ± {sd} ({min(values):.3f}–{max(values):.3f})"


def comparison_spread(adult):
    lines = []
    for attr in ("sex", "race"):
        runs = [run_comparison(adult, attr, n_boot=50, seed=seed, split_seed=seed)
                for seed in range(5)]
        lines += [
            f"#### {attr}", "",
            "| Method | Accuracy | Disparate impact | Dem. parity diff | Equalized odds diff |",
            "|---|---|---|---|---|",
        ]
        for rows in zip(*(run["rows"] for run in runs)):
            cells = [_spread_cell([row[metric]["point"] for row in rows]) for metric in METRICS]
            lines.append("| " + " | ".join([rows[0]["label"], *cells]) + " |")
        lines.append("")
    lines.append("5 stratified 80/20 splits (seeds 0–4), point estimates only.")
    return "\n".join(lines)


def reproduce_audits():
    with app._audit_lock:
        app._audit_cache.clear()

    timings = []
    lines = ["# Sample audits", ""]
    columns = [
        "Group", "N", "Positives", "Approval Rate", "Disparate impact vs largest group (CI)",
        "Equalized odds diff vs largest group (CI)", "Verdict",
    ]

    def timed_audit(dataset, attr, method):
        started = time.perf_counter()
        result = app.audit_sample(dataset, attr, method)
        seconds = time.perf_counter() - started
        timings.append({
            "dataset": dataset, "attribute": attr, "mitigation": method, "wall_seconds": seconds,
        })
        return result, seconds

    for dataset, attr in (
        (app.ADULT_DATASET, "sex"),
        (app.ADULT_DATASET, "race"),
        (app.ADULT_DATASET, app.INTERSECTION_COL),
        (app.SYNTHETIC_DATASET, "race"),
        (app.SYNTHETIC_DATASET, "gender"),
    ):
        (summary, table, _, _), seconds = timed_audit(dataset, attr, "none")
        lines += [
            f"## {dataset} — {attr}", "",
            summary.splitlines()[0], "",
            f"Wall time {seconds:.3f} s.", "",
            "| " + " | ".join(columns) + " |",
            "|" + "---|" * len(columns),
        ]
        for row in table[columns].itertuples(index=False, name=None):
            lines.append("| " + " | ".join(map(str, row)) + " |")
        lines.append("")

    lines += ["## Adult sex audit timings by mitigation", "",
              "| Method | Wall seconds |", "|---|---|"]
    for method, label in app.MITIGATION_METHODS.items():
        if method == "none":
            seconds = timings[0]["wall_seconds"]
        else:
            _, seconds = timed_audit(app.ADULT_DATASET, "sex", method)
        lines.append(f"| {label} | {seconds:.3f} |")

    write_text("audits.md", "\n".join(lines))
    write_json("timings.json", timings)
    timing_lines = [
        "| Dataset | Attribute | Mitigation | Wall seconds | Machine note |",
        "|---|---|---|---|---|",
    ]
    for row in timings:
        timing_lines.append(
            f"| {row['dataset']} | {row['attribute']} | {row['mitigation']} | "
            f"{row['wall_seconds']:.3f} | {MACHINE_NOTE} |"
        )
    write_text("timings.md", "\n".join(timing_lines) + "\n")


# The job sets MACHINE_NOTE (e.g. "HF Jobs cpu-xl") so timings name the machine they ran on.
MACHINE_NOTE = os.environ.get("MACHINE_NOTE", "machine not recorded")
METHOD_NAMES = {
    "space_baseline": "Scorecard (attribute as input)", "unaware": "Attribute not an input",
    "space_rw": "Reweighing (implemented here)", "space_cr": "Fairlearn CorrelationRemover",
    "space_to_dp": "Fairlearn ThresholdOptimizer DP", "eg_dp": "Fairlearn ExponentiatedGradient DP",
    "eg_eo": "Fairlearn ExponentiatedGradient EO", "to_eo": "Fairlearn ThresholdOptimizer EO",
}


def comparison_bases(comparisons):
    columns = ("5 numeric, LR", "full, LR", "full, HGB")
    lines = ["# Base model and feature comparison", "", "Cells show accuracy / DIR / EOD.", ""]
    for attr, results in comparisons.items():
        by_model = [{row["key"]: row for row in result["rows"]} for result in results]
        lines.extend([
            f"## {attr}", "",
            "| Method | " + " | ".join(columns) + " |",
            "|---|---|---|---|",
        ])
        for key in by_model[0]:
            cells = []
            for rows in by_model:
                points = (rows[key][metric]["point"] for metric in ("accuracy", "dir", "eod"))
                cells.append(" / ".join("n/a" if point is None else f"{point:.3f}" for point in points))
            lines.append("| " + " | ".join([METHOD_NAMES.get(key, key), *cells]) + " |")
        winners = []
        for column, rows in zip(columns, by_model):
            dirs = {key: row["dir"]["point"] for key, row in rows.items()
                    if row["dir"]["point"] is not None}
            winner = max(dirs, key=dirs.get) if dirs else "n/a"
            winners.append(f"{column} → {METHOD_NAMES.get(winner, winner)}")
        lines.extend(["", "Highest DIR by column — " + ", ".join(winners) + ".", ""])
    return "\n".join(lines)


def main():
    if not ADULT_FULL_CSV.is_file():
        raise FileNotFoundError(f"{ADULT_FULL_CSV} is required. Run python3 scripts/build_adult_full.py.")
    adult_full = load_adult_full()
    RESULTS.mkdir(exist_ok=True)
    generate_dataset(n_samples=4000, random_state=42).to_csv(app.SAMPLE_UPLOAD_CSV, index=False)
    print("data/sample_upload.csv")

    packages = ("numpy", "pandas", "scikit-learn", "fairlearn", "gradio", "matplotlib")
    write_json("versions.json", {"python": platform.python_version(),
                                 **{name: version(name) for name in packages}})
    adult = load_adult()
    comparisons = {}
    for attr in ("sex", "race"):
        configs = [
            ("comparison", adult, "numeric5", "lr"),
            ("comparison_full_lr", adult_full, "full", "lr"),
            ("comparison_full_hgb", adult_full, "full", "hgb"),
        ]
        comparisons[attr] = []
        for prefix, data, features, base in configs:
            result = run_comparison(data, attr, features=features, base=base)
            comparisons[attr].append(result)
            write_json(f"{prefix}_{attr}.json", result)
            write_text(f"{prefix}_{attr}.md", comparison_markdown(result))
    write_text("comparison_bases.md", comparison_bases(comparisons))
    write_text("comparison_seeds.md", comparison_spread(adult))
    write_text("benchmark_adult_sex.md", app.benchmark_sample(app.ADULT_DATASET, "sex"))
    write_text("benchmark_synthetic_race.md", app.benchmark_sample(app.SYNTHETIC_DATASET, "race"))
    reproduce_audits()
    reproduce_calibration()
    reproduce_calibration_report()
    reproduce_acs_report()
    fill_readme()


if __name__ == "__main__":
    main()
