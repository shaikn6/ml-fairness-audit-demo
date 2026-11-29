"""Build the two round-3 ACSIncome evaluation sets (no model is fitted here).

    python scripts/acs_round3_sets.py --data DIR --out OUT

DIR holds the files written by scripts/acs_build.py (2018). Writes to OUT:
  split_ids_unused.txt             rows of the 40 non-test states (Puerto Rico excluded)
                                   that are in neither the train nor the dev ids
  acs_income_2019_heldout.csv.gz   ACS PUMS 2019 1-Year rows from the 10 held-out states,
  split_ids_fresh2019.txt          built with the same folktables task, filter and groups
  manifest_round3.json             sha256, bytes and row counts of the files above
Run with the pins in scripts/requirements-acs.txt.

From 2019 the census replaced the relationship variable RELP with RELSHIPP
(new codes; same-sex spouses and partners split out; roomer/boarder merged into
roommate/housemate). folktables' ACSIncome task still reads RELP, so the 2019
rows are recoded with RELSHIPP_TO_RELP below. This recode is the only change to
the task definition; it was fixed before any model saw the 2019 rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.acs_build import RACE_GROUPS, heldout_states, id_strings, load_state, sha256  # noqa: E402

FRESH_YEAR = "2019"
# 2019 RELSHIPP code -> 2018 RELP code (20 reference person ... 38 non-institutional group quarters).
RELSHIPP_TO_RELP = {20: 0, 21: 1, 22: 13, 23: 1, 24: 13, 25: 2, 26: 3, 27: 4, 28: 5, 29: 6, 30: 7,
                    31: 8, 32: 9, 33: 10, 34: 12, 35: 14, 36: 15, 37: 16, 38: 17}


class _RecodedSource:
    """Wraps an ACSDataSource so that get_data() adds RELP recoded from RELSHIPP."""

    def __init__(self, source):
        self.source = source

    def get_data(self, **kwargs):
        raw = self.source.get_data(**kwargs)
        if "RELP" not in raw.columns:
            codes = raw["RELSHIPP"].astype(int)
            unknown = sorted(set(codes) - set(RELSHIPP_TO_RELP))
            assert not unknown, f"unmapped RELSHIPP codes {unknown}"
            raw["RELP"] = codes.map(RELSHIPP_TO_RELP)
        return raw


def unused_ids(data_dir: Path) -> list[str]:
    data = pd.read_csv(data_dir / "acs_income_2018.csv.gz", dtype={"SERIALNO": str},
                       usecols=["ST", "SERIALNO", "SPORDER"])
    held = set(heldout_states()) | {"PR"}
    pool = set(id_strings(data[~data["ST"].isin(held)]))
    used = set()
    for name in ("train", "dev"):
        used |= set((data_dir / f"split_ids_{name}.txt").read_text(encoding="utf-8").split())
    assert used <= pool
    return sorted(pool - used)


def fresh_rows(year: str = FRESH_YEAR) -> pd.DataFrame:
    from folktables import ACSDataSource

    source = _RecodedSource(ACSDataSource(survey_year=year, horizon="1-Year", survey="person", root_dir="/tmp/acs_raw"))
    frames = []
    for state in heldout_states():
        frame = load_state(source, state)
        frames.append(frame[frame["RAC1P"].isin(list(RACE_GROUPS))])
        print(f"STATE {year} {state} rows={len(frames[-1])}", flush=True)
    data = pd.concat(frames, ignore_index=True)
    data["group"] = data["RAC1P"].astype(int).map(RACE_GROUPS)
    data["id"] = id_strings(data)
    assert data["id"].is_unique
    return data.sort_values("id").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    files = {}
    ids = unused_ids(Path(args.data))
    path = out / "split_ids_unused.txt"
    path.write_text("\n".join(ids) + "\n", encoding="utf-8")
    files[path.name] = (path, len(ids))

    fresh = fresh_rows()
    path = out / f"acs_income_{FRESH_YEAR}_heldout.csv.gz"
    fresh.drop(columns="id").to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
    files[path.name] = (path, len(fresh))
    path = out / f"split_ids_fresh{FRESH_YEAR}.txt"
    path.write_text("\n".join(fresh["id"]) + "\n", encoding="utf-8")
    files[path.name] = (path, len(fresh))

    manifest = {
        "unused_rule": "2018 rows of non-held-out states excluding PR, minus train and dev ids",
        "fresh_source": f"ACS PUMS {FRESH_YEAR} 1-Year person files via folktables ACSIncome, held-out states only",
        "fresh_recode": "RELP recoded from RELSHIPP with RELSHIPP_TO_RELP",
        "heldout_states": heldout_states(),
        "group_counts_fresh": fresh["group"].value_counts().to_dict(),
        "positives_fresh": int(fresh["label"].sum()),
        "files": {name: {"sha256": sha256(p), "bytes": p.stat().st_size, "rows": n} for name, (p, n) in files.items()},
    }
    (out / "manifest_round3.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print("MANIFEST_R3 " + json.dumps(manifest))


if __name__ == "__main__":
    main()
