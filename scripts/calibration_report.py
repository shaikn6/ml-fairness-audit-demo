"""Format results/calibration.json (the frozen simulation run) as results/calibration.md."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit.calibration import CURRENT, VARIANTS  # noqa: E402

SHORT = {
    "round-2 rule: 30 labels for every check, per-group 95%": "Round-2 rule",
    "30 labels for EOD only, per-group 95%, no exact guard": "EOD-only minimum",
    "30 labels for EOD only, Bonferroni, no exact guard": "+ Bonferroni",
    CURRENT: "Current (+ exact guard)",
}


def cell(rate):
    return f"{rate['rate']:.3f} [{rate['lo']:.3f}, {rate['hi']:.3f}]"


def report(rows):
    names = list(VARIANTS)
    head = "| Scenario | True DI | " + " | ".join(SHORT[n] for n in names) + " |"
    rule = "|---|---|" + "---|" * len(names)
    by = {}
    for row in rows:
        if row["kind"] != "coverage":
            by.setdefault((row["kind"], row["design"], row["true_di"]), {})[row["variant"]] = row
    seeds = sorted({row["seed"] for row in rows})
    n_sims = sorted({row["n_sims"] for row in rows})
    lines = [
        "# Verdict calibration",
        "",
        f"Frozen run: {n_sims[0]:,} simulated data sets per scenario, seeds {seeds[0]}-{seeds[-1]} "
        "(frozen in `frozen/calibration_round3.sha256.txt` before the run; the rule was chosen on other seeds). "
        "Every data set is audited by all four rules. Cells: rate [95% Wilson interval].",
        "",
        "Rules: **Round-2 rule** = 30 rows of each label for every check, per-group 95% intervals. "
        "**EOD-only minimum** = the 30-label minimum applies only to equalized odds. "
        "**+ Bonferroni** = intervals at level 1 - 0.05 / (non-reference groups), 4,000 draws. "
        "**Current** = also requires the exact binomial bound on the group's own selection rate to clear "
        "the threshold.",
        "",
        "## False FAIL: no threshold truly breached (true DI >= 0.8)",
        "",
        "Share of simulations with at least one FAIL. Target for the current rule: at most 0.05.",
        "",
        head, rule,
    ]
    for (kind, design, di), variants in by.items():
        if di >= 0.8:
            lines.append(f"| {design} | {di:.2f} | " + " | ".join(cell(variants[n]["any_fail"]) for n in names) + " |")
    lines += [
        "",
        "At a true DI of exactly 0.80 the nominal one-sided rate is 0.025. Two groups give "
        f"{by[('planted', 'two groups (2,000 + 500 rows)', 0.8)][CURRENT]['any_fail']['rate']:.3f} under the "
        "current rule (the correction changes nothing with one comparison).",
        "",
        "## Detection rate: planted disparity (true DI < 0.8)",
        "",
        "Share of planted (non-reference) groups that FAIL, by group size. Every non-reference group has "
        "the planted DI; true equalized-odds gap 0.",
        "",
        "| Scenario | True DI | Groups | " + " | ".join(SHORT[n] for n in names) + " |",
        "|---|---|---|" + "---|" * len(names),
    ]
    for (kind, design, di), variants in by.items():
        if kind == "planted" and di < 0.8:
            for band in variants[CURRENT]["group_fail_by_size"]:
                lines.append(f"| {design} | {di:.2f} | {band} | "
                             + " | ".join(cell(variants[n]["group_fail_by_size"][band]) for n in names) + " |")
    lines += [
        "",
        "## INCONCLUSIVE share per group",
        "",
        "Share of non-reference groups whose point estimate breaches a threshold without confirmation.",
        "",
        head, rule,
    ]
    for (kind, design, di), variants in by.items():
        lines.append(f"| {design} | {di:.2f} | " + " | ".join(cell(variants[n]["group_inconclusive"]) for n in names) + " |")
    lines += ["", "## Interval coverage", "", "| Design | Group | Check | Coverage |", "|---|---|---|---|"]
    for row in rows:
        if row["kind"] == "coverage":
            lines.append(f"| {row['design']} | {row['group']} | {row['metric']} | {cell(row)} |")
    lines += ["", "Nominal coverage is 0.95 for every row."]
    return "\n".join(lines) + "\n"


def main(src=ROOT / "results" / "calibration.json", out=ROOT / "results" / "calibration.md"):
    rows = json.loads(Path(src).read_text(encoding="utf-8"))
    Path(out).write_text(report(rows), encoding="utf-8")
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
