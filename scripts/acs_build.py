"""Build the ACSIncome held-out-states data set and its frozen split ids.

Source: US Census ACS PUMS 2018 1-Year person files, downloaded and filtered
by folktables (ACSIncome task: features, PINCP > 50,000 label, adult_filter).
Run with the pins in scripts/requirements-acs.txt:

    python scripts/acs_build.py --out /tmp/acs_out

Writes acs_income_2018.csv.gz, split_ids_{train,dev,test}.txt and
manifest.json (sha256 of every file, row counts and the split rule). The split
rule is fixed here, before any model sees the data: 10 states drawn with a
fixed seed are held out as the test set; dev and train rows are drawn from the
other states (Puerto Rico excluded from this experiment).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

# folktables' state_list (50 states + PR).
STATES = ["AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL", "IN",
          "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV",
          "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN",
          "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "PR"]
# The four largest RAC1P groups, as in Cruz & Hardt (ICLR 2024); other codes are dropped.
RACE_GROUPS = {1: "White", 2: "Black", 6: "Asian", 8: "Other"}
HELDOUT_SEED, N_HELDOUT = 20261125, 10
SPLIT_SEED, N_DEV, N_TRAIN = 0, 100_000, 200_000
ID_COLS = ["ST", "SERIALNO", "SPORDER"]


def heldout_states() -> list[str]:
    pool = sorted(s for s in STATES if s != "PR")
    return sorted(np.random.default_rng(HELDOUT_SEED).choice(pool, N_HELDOUT, replace=False).tolist())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def id_strings(df: pd.DataFrame) -> pd.Series:
    return df["ST"].astype(str) + "," + df["SERIALNO"].astype(str) + "," + df["SPORDER"].astype(str)


def load_state(source, state: str) -> pd.DataFrame:
    from folktables import ACSIncome, adult_filter

    raw = source.get_data(states=[state], download=True)
    kept = adult_filter(raw)
    X, y, _ = ACSIncome.df_to_pandas(raw)
    # Features come from folktables' own conversion (same row order as the filter);
    # the ids it drops are taken from the filtered raw rows.
    assert len(kept) == len(X), state
    frame = kept[ID_COLS].reset_index(drop=True).copy()
    frame[ACSIncome.features] = X.reset_index(drop=True).to_numpy(dtype=float)
    frame["label"] = y.to_numpy().ravel().astype(int)
    frame["ST"] = state
    return frame


def main() -> None:
    from folktables import ACSDataSource

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--states", nargs="*", default=STATES)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    source = ACSDataSource(survey_year="2018", horizon="1-Year", survey="person", root_dir="/tmp/acs_raw")
    frames, dropped = [], 0
    for state in args.states:
        frame = load_state(source, state)
        keep = frame["RAC1P"].isin(list(RACE_GROUPS))
        dropped += int((~keep).sum())
        frames.append(frame[keep])
        print(f"STATE {state} rows={int(keep.sum())}", flush=True)
    data = pd.concat(frames, ignore_index=True)
    data["group"] = data["RAC1P"].astype(int).map(RACE_GROUPS)
    data["id"] = id_strings(data)
    assert data["id"].is_unique
    data = data.sort_values("id").reset_index(drop=True)

    held = heldout_states()
    test = data.loc[data["ST"].isin(held), "id"]
    pool = data.loc[~data["ST"].isin(held + ["PR"]), "id"].to_numpy()
    order = np.random.default_rng(SPLIT_SEED).permutation(len(pool))
    splits = {"dev": pool[order[:N_DEV]], "train": pool[order[N_DEV:N_DEV + N_TRAIN]], "test": test.to_numpy()}

    files = {}
    csv_path = out / "acs_income_2018.csv.gz"
    data.drop(columns="id").to_csv(csv_path, index=False, compression={"method": "gzip", "mtime": 0})
    files[csv_path.name] = csv_path
    for name, ids in splits.items():
        path = out / f"split_ids_{name}.txt"
        path.write_text("\n".join(sorted(ids)) + "\n", encoding="utf-8")
        files[path.name] = path
    manifest = {
        "source": "ACS PUMS 2018 1-Year person files via folktables ACSIncome",
        "groups": RACE_GROUPS, "rows_other_race_dropped": dropped,
        "heldout_rule": f"numpy default_rng({HELDOUT_SEED}).choice(sorted 50 states, {N_HELDOUT}, replace=False)",
        "heldout_states": held,
        "split_rule": (f"non-held-out states excluding PR, ids sorted, default_rng({SPLIT_SEED}).permutation: "
                       f"first {N_DEV:,} dev, next {N_TRAIN:,} train"),
        "rows_total": len(data),
        "rows": {name: int(len(ids)) for name, ids in splits.items()},
        "files": {name: {"sha256": sha256(path), "bytes": path.stat().st_size} for name, path in files.items()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print("MANIFEST " + json.dumps(manifest))


if __name__ == "__main__":
    main()
