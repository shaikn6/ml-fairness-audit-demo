"""Check the current holdout and the saved report tables."""

import json
from pathlib import Path

import pytest

from audit.fairlearn_compare import METRICS, comparison_markdown, run_comparison
from audit.real_data import ADULT_LABEL_COL, holdout_split, load_adult
from scripts.calibration_report import report

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


@pytest.mark.parametrize("attr", ("sex", "race"))
def test_comparison_reproduces_saved_results(attr):
    saved = json.loads((RESULTS / f"comparison_{attr}.json").read_text(encoding="utf-8"))
    actual = run_comparison(load_adult(), attr, n_boot=saved["n_boot"])
    assert [row["key"] for row in actual["rows"]] == [row["key"] for row in saved["rows"]]
    for current, expected in zip(actual["rows"], saved["rows"]):
        for metric in METRICS:
            # Seeded bootstrap draws, so the intervals must reproduce as well as the points.
            for part in ("point", "lo", "hi"):
                value, saved_value = current[metric][part], expected[metric][part]
                if saved_value is None:
                    assert value is None
                else:
                    assert value is not None
                    assert round(value, 3) == round(saved_value, 3), (current["key"], metric, part)


@pytest.mark.parametrize("attr", ("sex", "race"))
def test_comparison_uses_the_audit_holdout(attr):
    adult = load_adult()
    train, test = holdout_split(adult[ADULT_LABEL_COL], adult[attr])
    held_out = adult.iloc[test]
    actual = run_comparison(adult, attr, n_boot=50)

    assert actual["n_train"] == len(train)
    assert actual["n_test"] == len(test)
    expected = held_out.groupby(attr)[ADULT_LABEL_COL].agg(["size", "sum"])
    assert actual["groups"] == [
        {"name": name, "n": size, "positives": positives}
        for name, size, positives in expected.itertuples()
    ]


@pytest.mark.parametrize("attr", ("sex", "race"))
def test_comparison_markdown_matches_saved_results(attr):
    json_path = RESULTS / f"comparison_{attr}.json"
    markdown_path = RESULTS / f"comparison_{attr}.md"
    for path in (json_path, markdown_path):
        if not path.is_file():
            pytest.skip(f"Reproduced results unavailable: {path.name}")
    with json_path.open(encoding="utf-8") as file:
        saved = json.load(file)
    rendered = comparison_markdown(saved)
    archived = markdown_path.read_text(encoding="utf-8")
    assert rendered == archived


def test_readme_includes_reproduced_tables():
    names = ("comparison_bases.md", "benchmark_adult_sex.md", "calibration.md",
             "timings.md", "acs_income.md", "acs_income_r3.md")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in names:
        assert (RESULTS / name).is_file(), name
        assert (RESULTS / name).read_text(encoding="utf-8").strip() in readme, name


def test_calibration_markdown_matches_frozen_results():
    rows = json.loads((RESULTS / "calibration.json").read_text(encoding="utf-8"))
    assert report(rows) == (RESULTS / "calibration.md").read_text(encoding="utf-8")
