"""Write results/acs_income.md from the saved ACSIncome evaluations."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit.acs_report import RESULTS, load, report_markdown, round3_markdown  # noqa: E402


def main():
    result = load()
    if result is None:
        print("Skipping ACSIncome report because results/acs_income.json is absent.")
        return
    cruz_hardt = load(RESULTS / "acs_cruz_hardt.json")
    (RESULTS / "acs_income.md").write_text(report_markdown(result, cruz_hardt), encoding="utf-8")
    print("results/acs_income.md")
    round3 = load(RESULTS / "acs_income_r3.json")
    if round3 is not None:
        (RESULTS / "acs_income_r3.md").write_text(round3_markdown(round3, result), encoding="utf-8")
        print("results/acs_income_r3.md")


if __name__ == "__main__":
    main()
