"""Check the archived ACSIncome report and its dev-only selection rule."""

from pathlib import Path

import pytest
from matplotlib.figure import Figure

from audit.acs_report import RESULTS, load, report_markdown, tradeoff_figure

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def saved_result():
    result = load()
    if result is None:
        pytest.skip("Reproduced results unavailable: acs_income.json")
    return result


def test_report_matches_saved_markdown(saved_result):
    markdown = RESULTS / "acs_income.md"
    if not markdown.is_file():
        pytest.skip("Reproduced results unavailable: acs_income.md")
    cruz_hardt = load(RESULTS / "acs_cruz_hardt.json")
    assert report_markdown(saved_result, cruz_hardt) == markdown.read_text(encoding="utf-8")


def test_manifest_matches_frozen_hashes(saved_result):
    frozen = ROOT / "frozen" / "acs_income_heldout_states.sha256.txt"
    expected = {}
    for line in frozen.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            digest, name = line.split()
            expected[name] = digest
    assert expected
    for name, digest in expected.items():
        assert saved_result["manifest"]["files"][name]["sha256"] == digest, name


def test_selections_maximize_dev_accuracy_within_target(saved_result):
    points = {point["key"]: point for point in saved_result["points"]}
    for selection in saved_result["selections"]:
        _, metric, _, target = selection["constraint"].split()
        assert metric in ("eod", "dpd")
        assert float(target) == 0.05
        family_base = selection["family"], selection["base"]
        eligible = {
            key: point["dev"]["accuracy"]["point"]
            for key, point in points.items()
            if (point["family"], point["base"]) == family_base
            and point["dev"][metric]["point"] <= 0.05
        }
        key = selection["key"]
        if key is None:
            assert not eligible, selection
        else:
            assert key in eligible, selection
            assert eligible[key] == max(eligible.values()), selection


@pytest.fixture
def tiny_result():
    scores = {
        "accuracy": {"point": 0.8, "lo": 0.7, "hi": 0.9},
        "eod": {"point": 0.04, "lo": 0.03, "hi": 0.06},
        "dpd": {"point": 0.10, "lo": 0.05, "hi": 0.15},
        "dir": {"point": 0.75, "lo": 0.65, "hi": 0.85},
    }
    return {
        "manifest": {"heldout_states": ["AL", "CO"]},
        "rows": {"train": 40, "dev": 20, "test": 20},
        "group_counts": {"test": {"White": 10, "Black": 10}},
        "positives": {"test": 10},
        "n_boot": 1000,
        "points": [
            {"key": "strict", "family": "Strict", "base": "lr", "knob": "fit on dev",
             "dev": scores, "test": {**scores, "eod": {"point": 0.08, "lo": 0.06, "hi": 0.12}}},
            {"key": "hgb_t0.50", "family": "Unconstrained", "base": "hgb", "knob": "threshold 0.50",
             "dev": {**scores, "eod": {"point": 0.10, "lo": 0.09, "hi": 0.11}}, "test": scores},
        ],
        "selections": [
            {"constraint": "dev eod <= 0.05", "family": "Strict", "base": "lr", "key": "strict"},
            {"constraint": "dev eod <= 0.05", "family": "Unconstrained", "base": "hgb", "key": None},
        ],
        "per_state": {"strict": {"AL": {"accuracy": 0.7, "eod": 0.1, "dpd": 0.15},
                                 "CO": {"accuracy": 0.9, "eod": 0.05, "dpd": 0.05}}},
    }


def test_tradeoff_figure_has_two_axes(tiny_result):
    figure = tradeoff_figure(tiny_result)
    assert isinstance(figure, Figure)
    assert [axis.get_xlabel() for axis in figure.axes] == ["EOD", "DPD"]


def test_report_includes_null_selection(tiny_result):
    markdown = report_markdown(tiny_result)
    assert "no setting met the target on dev" in markdown
    assert "1 of 1 selected points had test EOD above 0.05" in markdown
    assert "All 2 trade-off points (test)" in markdown


def test_round3_keeps_round2_selections_and_never_scores_2018_test():
    import json
    from pathlib import Path

    results = Path(__file__).resolve().parents[1] / "results"
    r2 = json.loads((results / "acs_income.json").read_text(encoding="utf-8"))
    r3 = json.loads((results / "acs_income_r3.json").read_text(encoding="utf-8"))
    new = {(s["constraint"], s["family"], s["base"]): s["key"] for s in r3["selections"]}
    for s in r2["selections"]:
        assert new[(s["constraint"], s["family"], s["base"])] == s["key"]
    assert set(r3["rows"]) == {"train", "dev", "unused", "fresh2019"}
    assert all("test" not in point for point in r3["points"])


def test_round3_markdown_matches_saved_file():
    from pathlib import Path

    from audit.acs_report import load, round3_markdown

    results = Path(__file__).resolve().parents[1] / "results"
    expected = round3_markdown(load(results / "acs_income_r3.json"), load(results / "acs_income.json"))
    assert (results / "acs_income_r3.md").read_text(encoding="utf-8") == expected
