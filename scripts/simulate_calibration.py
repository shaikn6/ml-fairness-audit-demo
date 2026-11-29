"""Simulate the verdict rules on fixed seeds and write results/calibration.json.

The seeds, scenarios and this code are frozen in frozen/calibration_round3.sha256.txt
before the run: seeds from FROZEN_SEED_BASE were never used to choose the rule
(the rule was chosen on development seeds 6100-6114). results/calibration.md is
formatted from the JSON by scripts/calibration_report.py.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit.calibration import (  # noqa: E402
    NULL_DESIGNS, PLANTED_DI, SIZE_DESIGNS, simulate_coverage, simulate_null, simulate_planted,
)

FROZEN_SEED_BASE = 7300
N_SIMS = 1000


def tasks():
    """(kind, design, true DI, seed) for every scenario, seeds assigned in order."""
    out = [("planted", design, di) for design in SIZE_DESIGNS for di in PLANTED_DI]
    out += [("null", design, 1.0) for design in NULL_DESIGNS]
    out += [("coverage", "coverage", None)]
    return [(kind, design, di, FROZEN_SEED_BASE + i) for i, (kind, design, di) in enumerate(out)]


def run_task(task, n_sims=N_SIMS):
    kind, design, di, seed = task
    if kind == "planted":
        return simulate_planted(design, di, n_sims, seed)
    if kind == "null":
        return simulate_null(design, n_sims, seed)
    return simulate_coverage(n_sims, seed)


def main(n_sims=N_SIMS, out=ROOT / "results" / "calibration.json"):
    from joblib import Parallel, delayed

    # Scenarios are independent and single-threaded, so run them in parallel.
    batches = Parallel(n_jobs=-1)(delayed(run_task)(task, n_sims) for task in tasks())
    rows = [row for batch in batches for row in batch]
    Path(out).parent.mkdir(exist_ok=True)
    Path(out).write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    print(f"WROTE {out} rows {len(rows)}")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:2]))
