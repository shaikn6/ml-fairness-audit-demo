"""Check the verdict rule against the frozen calibration run."""

import json
from pathlib import Path

from audit.calibration import CURRENT
from scripts.simulate_calibration import run_task, tasks

RESULT = Path(__file__).resolve().parents[1] / "results" / "calibration.json"
ADULT_DESIGN = "Adult sex x race sizes (10 groups, 5,747 to 34 rows)"
ROUND_2 = "round-2 rule: 30 labels for every check, per-group 95%"


def _rows():
    return json.loads(RESULT.read_text(encoding="utf-8"))


def test_frozen_seeds_and_simulation_counts():
    rows = _rows()
    assert {row["seed"] for row in rows} == set(range(7300, 7315))
    for row in rows:
        if row["kind"] in ("planted", "null"):
            assert row["n_sims"] == 1000


def test_current_rule_meets_false_fail_target():
    rows = [row for row in _rows() if row["kind"] in ("planted", "null")
            and row["variant"] == CURRENT and row["true_di"] >= 0.8]
    assert rows
    for row in rows:
        assert row["any_fail"]["rate"] <= 0.05, row


def test_round_2_rule_exceeds_target_at_adult_boundary():
    row = next(row for row in _rows() if row["design"] == ADULT_DESIGN
               and row["true_di"] == 0.8 and row["variant"] == ROUND_2)
    assert row["any_fail"]["rate"] > 0.05


def test_detection_falls_as_planted_disparity_narrows():
    rates = {row["true_di"]: row["group_fail_by_size"]["groups of 400+ rows"]["rate"]
             for row in _rows() if row["kind"] == "planted"
             and row["design"] == ADULT_DESIGN and row["variant"] == CURRENT}
    assert rates[0.5] > rates[0.6] > rates[0.7]


def test_reproduce_frozen_two_group_boundary():
    task = next(task for task in tasks() if task[-1] == 7303)
    actual = json.loads(json.dumps(run_task(task)))
    assert actual == [row for row in _rows() if row["seed"] == 7303]
