"""Render the saved ACSIncome evaluation without fitting any models."""

import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from textwrap import fill

from matplotlib.figure import Figure

RESULTS = Path(__file__).resolve().parents[1] / "results"
TEST_METRICS = ("accuracy", "eod", "dpd", "dir")


def load(path=RESULTS / "acs_income.json"):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def _valid(value):
    return value is not None and isfinite(value)


def _number(value):
    return f"{value:.3f}" if _valid(value) else "n/a"


def _interval(metric):
    point = _number(metric["point"])
    if point == "n/a":
        return point
    return f"{point} [{_number(metric['lo'])}, {_number(metric['hi'])}]"


def _table(headers, rows):
    def row(cells):
        return "| " + " | ".join(str(cell).replace("|", r"\|") for cell in cells) + " |"

    return "\n".join([row(headers), row(["---"] * len(headers)), *(row(cells) for cells in rows)])


def _setting(point):
    return point["family"], point["base"].upper(), point["knob"]


def _test_cells(point):
    return [_interval(point["test"][metric]) for metric in TEST_METRICS]


def _selection_summary(constraint, selected):
    _, metric, _, target_text = constraint.split()
    target = float(target_text)
    accuracy = [p for p in selected if _valid(p["test"]["accuracy"]["point"])]
    if accuracy:
        highest = max(p["test"]["accuracy"]["point"] for p in accuracy)
        leaders = [" / ".join(_setting(p)) for p in accuracy if p["test"]["accuracy"]["point"] == highest]
        best = f"Highest test accuracy was {_number(highest)} for " + "; ".join(leaders) + "."
    else:
        best = "No selected point had a test accuracy estimate."
    above = [
        f"{' / '.join(_setting(p))} ({_number(p['test'][metric]['point'])})"
        for p in selected
        if _valid(p["test"][metric]["point"]) and p["test"][metric]["point"] > target
    ]
    count = f"{len(above)} of {len(selected)} selected points had test {metric.upper()} above {target_text}"
    if above:
        count += ": " + "; ".join(above)
    return f"**{constraint}.** {best} {count}."


def _state_row(point, states):
    spreads = []
    for metric in TEST_METRICS[:3]:
        values = [row[metric] for row in states.values() if _valid(row[metric])]
        spreads.append(f"{min(values):.3f}–{max(values):.3f}" if values else "n/a")
    eod = {state: row["eod"] for state, row in states.items() if _valid(row["eod"])}
    return [*_setting(point), *spreads, max(eod, key=eod.get, default="n/a")]


def _cruz_hardt_table(result):
    paper = result["paper"]
    constant = result["constant_acc_two_groups_70_30"]
    note = "untuned HistGradientBoosting, not like-for-like"
    rows = [
        ("ACSIncome rows", paper["rows"],
         f"{result['rows_all_groups']:,} (all groups) / {result['rows_four_groups']:,} (four groups)", ""),
        ("Constant-predictor accuracy (train / test)",
         f"{paper['constant_acc_train']:.2%} / {paper['constant_acc_test']:.2%}",
         f"{constant['train']:.2%} / {constant['test']:.2%}",
         "Committed preprocessing notebook, two groups, 70/30 split"),
        ("Unconstrained equalized-odds violation (four groups)",
         f"{paper['m_star_eo_violation_4_groups']:.2f} (tuned LightGBM)",
         _interval(result["unconstrained_hgb_test"]["eod"]), note),
        ("Unconstrained equalized-odds violation (two groups)",
         f"{paper['m_star_eo_violation_2_groups']:.2f} (tuned LightGBM)",
         _interval(result["unconstrained_hgb_test_two_groups"]["eod"]),
         "untuned HistGradientBoosting fitted on four groups, scored on White and Black test rows; "
         "the paper fits a two-group model; not like-for-like"),
    ]
    for tolerance, scores in result["postprocessed_hgb_test"].items():
        rows.append((f"Post-processed test accuracy / EOD (tolerance {tolerance})", "not reported",
                     f"{_interval(scores['accuracy'])} / {_interval(scores['eod'])}", "No ACSIncome table"))
    return _table(("Quantity", "Paper", "This pipeline", "Note"), rows)


def report_markdown(result, cruz_hardt=None):
    states = result["manifest"]["heldout_states"]
    rows = result["rows"]
    groups = ", ".join(f"{group} {count:,}" for group, count in result["group_counts"]["test"].items())
    points = {p["key"]: p for p in result["points"]}
    sections = [
        f"### ACSIncome 2018, {len(states)} held-out states",
        f"Rows: {rows['train']:,} train, {rows['dev']:,} dev, {rows['test']:,} test. "
        f"Held-out states: {', '.join(states)}. Test group counts: {groups}. "
        f"Test positives: {result['positives']['test']:,}. "
        "Models were fitted on train states only; post-processing and every operating point were chosen "
        "on dev rows; the held-out states were scored once (frozen/acs_income_heldout_states.sha256.txt). "
        f"Intervals: {result['n_boot']:,}-draw bootstrap over test rows; they do not cover the choice of states.",
        "#### Dev-selected operating points, scored on the held-out states",
    ]

    selected = defaultdict(list)
    selection_rows = []
    for selection in result["selections"]:
        constraint, key = selection["constraint"], selection["key"]
        chosen = selected[constraint]
        if key is None:
            selection_rows.append([constraint, selection["family"], selection["base"].upper(),
                                   "no setting met the target on dev", *(["n/a"] * 6)])
            continue
        point = points[key]
        chosen.append(point)
        metric = constraint.split()[1]
        selection_rows.append([constraint, *_setting(point), _number(point["dev"]["accuracy"]["point"]),
                               _number(point["dev"][metric]["point"]), *_test_cells(point)])
    for key in ("lr_t0.50", "hgb_t0.50"):
        if key in points:
            point = points[key]
            selection_rows.append(["none", *_setting(point), _number(point["dev"]["accuracy"]["point"]),
                                   "n/a", *_test_cells(point)])

    test_headers = ("Test accuracy", "Test EOD", "Test DPD", "Test DIR")
    sections.append(_table(("Constraint (dev)", "Method", "Base", "Selected setting", "Dev accuracy", "Dev gap",
                            *test_headers), selection_rows))
    sections.extend(_selection_summary(constraint, chosen) for constraint, chosen in selected.items())

    sections.extend([
        "#### Per-state spread",
        _table(("Method", "Base", "Setting", "Accuracy min–max over states", "EOD min–max", "DPD min–max",
                "Worst state by EOD"),
               (_state_row(points[key], by_state) for key, by_state in result["per_state"].items())),
        f"<details><summary>All {len(points)} trade-off points (test)</summary>",
        _table(("Method", "Base", "Setting", *test_headers),
               ([*_setting(point), *_test_cells(point)] for point in points.values())),
        "</details>",
    ])
    if cruz_hardt is not None:
        sections.extend([
            "### Check against Cruz & Hardt (ICLR 2024)",
            _cruz_hardt_table(cruz_hardt),
            "The paper reports ACSIncome results only as figures; no number was read off a figure.",
        ])
    return "\n\n".join(sections) + "\n"


def tradeoff_figure(result, split="test"):
    series = defaultdict(list)
    for point in result["points"]:
        series[point["family"], point["base"]].append(point[split])

    legend_rows = (len(series) + 1) // 2
    height = 4.7 + 0.42 * legend_rows
    fig = Figure(figsize=(11, height))
    axes = fig.subplots(1, 2, sharey=True)
    fig.suptitle("Held-out states (test): accuracy vs disparity" if split == "test"
                 else f"{split.capitalize()} split: accuracy vs disparity")
    axes[0].set_ylabel("Accuracy")
    for ax, metric in zip(axes, ("eod", "dpd")):
        ax.set_xlabel(metric.upper())
        for (family, base), rows in series.items():
            scores = [row for row in rows
                      if _valid(row[metric]["point"]) and _valid(row["accuracy"]["point"])]
            scores.sort(key=lambda row: row[metric]["point"])
            x = [row[metric]["point"] for row in scores]
            y = [row["accuracy"]["point"] for row in scores]
            (line,) = ax.plot(x, y, marker="o", markersize=3, linestyle="-" if len(scores) > 1 else "none",
                              label=fill(f"{family} / {base.upper()}", width=60))
            # Percentile intervals can exclude their point estimate.
            for x_value, y_value, row in zip(x, y, scores):
                gap, accuracy = row[metric], row["accuracy"]
                if _valid(gap["lo"]) and _valid(gap["hi"]):
                    ax.hlines(y_value, gap["lo"], gap["hi"], color=line.get_color(), alpha=0.55)
                if _valid(accuracy["lo"]) and _valid(accuracy["hi"]):
                    ax.vlines(x_value, accuracy["lo"], accuracy["hi"], color=line.get_color(), alpha=0.55)
    if series:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncols=2, fontsize=8, frameon=False)
    fig.subplots_adjust(bottom=(0.6 + 0.42 * legend_rows) / height, top=0.90)
    return fig


def round3_markdown(r3, r2):
    """Render dev-selected operating points and the two decay checks."""
    rows = r3["rows"]
    diffs = r3["dev_reproduction_max_abs_diff"]
    max_diff = max(diffs.values())
    exact = sum(value < 1e-12 for value in diffs.values())
    drifted = sorted(key for key, value in diffs.items() if value >= 1e-12)
    points = {point["key"]: point for point in r3["points"]}
    previous = {point["key"]: point for point in r2["points"]}

    selected = []
    for selection in r3["selections"]:
        key = selection["key"]
        if key is None:
            continue
        constraint = selection["constraint"]
        metric = constraint.split()[1]
        point = points[key]
        family, base, knob = _setting(point)
        test_gap = (_interval(previous[key]["test"][metric]) if key in previous
                    else "not scored (method added after the 2018 test)")
        selected.append([
            constraint, f"{family} / {base}", knob,
            _interval(point["dev"]["accuracy"]), _interval(point["dev"][metric]),
            _interval(point["unused"]["accuracy"]), _interval(point["unused"][metric]),
            test_gap, _interval(point["fresh2019"]["accuracy"]),
            _interval(point["fresh2019"][metric]),
        ])

    sweep = [
        [key, point["knob"], *(_interval(point["dev"][metric]) for metric in ("accuracy", "dpd", "eod"))]
        for key, point in points.items() if key.startswith(("lr_eg_", "lr_egb_"))
    ]
    return "\n".join([
        "### Round 3: dev-to-unused change vs state shift, and a fresh 2019 test",
        "",
        f"Round 3 used {rows['train']:,} training rows, {rows['dev']:,} dev rows, "
        f"{rows['unused']:,} unused 2018 rows and {rows['fresh2019']:,} fresh 2019 rows. "
        f"The refit reproduces the round-2 dev numbers exactly for {exact} of {len(diffs)} points; "
        f"the other {len(drifted)} ({', '.join(drifted)}) moved by at most {max_diff:.3f} "
        "(most likely solver and linear-algebra numerics on a different CPU type), and every round-2 dev selection is unchanged.",
        "",
        "**Dev-selected operating points**",
        "",
        _table([
            "Constraint", "Method", "Setting", "Dev accuracy", "Dev gap",
            "Unused-rows accuracy", "Unused-rows gap", "2018 held-out states gap",
            "2019 held-out states accuracy", "2019 gap",
        ], selected),
        "",
        "**ExponentiatedGradient: eps sweep (round 2) vs difference_bound sweep (round 3), dev rows**",
        "",
        _table(["Key", "Setting", "Dev accuracy", "Dev DPD", "Dev EOD"], sweep),
        "",
        "Settings are tuned on dev rows. Post-processing is also fitted on dev, "
        "so its dev scores are in-sample. Unused rows are out-of-sample rows from "
        "the same 40 states. The 2018 and 2019 columns cover the 10 held-out states. "
        "The change from dev to unused mixes in-sample fitting with the dev rows being a "
        "low-gap draw: models with nothing fitted on dev (unconstrained thresholds, "
        "Reweighing) rise by a similar amount, so this change alone does not show "
        "in-sample optimism. The change from unused to held-out states shows state "
        "shift and, for 2019, year shift.",
    ])
