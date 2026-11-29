"""Check ACSIncome data files against the frozen sha256 lists, optionally after rebuilding them.

    python scripts/acs_verify.py --dir DIR                 # check files already on disk
    python scripts/acs_verify.py --rebuild --dir DIR       # rebuild from census.gov first, then check

The files live in the private dataset 9mark9/push10-scratch (folders
ml-fairness-audit-demo/acs and ml-fairness-audit-demo/acs_r3). --rebuild runs
scripts/acs_build.py and scripts/acs_round3_sets.py (pins:
scripts/requirements-acs.txt). The id files are the canonical check; a .csv.gz
hash can differ on another zlib build even when the rows are identical, so a
.csv.gz mismatch is reported but does not fail when every id file matches.
Prints VERIFY lines and exits 1 if any id file is missing or differs.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = [ROOT / "frozen" / "acs_income_heldout_states.sha256.txt", ROOT / "frozen" / "acs_round3.sha256.txt"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_data_files() -> dict[str, str]:
    """name -> sha256 for every data file (not code path) listed in the frozen files."""
    out = {}
    for frozen in FROZEN:
        if not frozen.is_file():
            continue
        for line in frozen.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and len(parts[0]) == 64 and "/" not in parts[1]:
                out[parts[1]] = parts[0]
    return out


def verify(data_dir: Path) -> bool:
    ok = True
    for name, digest in sorted(expected_data_files().items()):
        path = data_dir / name
        canonical = not name.endswith(".csv.gz")
        if not path.is_file():
            print(f"VERIFY MISSING {name}")
            ok = ok and not canonical
            continue
        match = sha256(path) == digest
        print(f"VERIFY {'OK' if match else 'MISMATCH'} {name}" + ("" if canonical else " (gzip, informational)"))
        ok = ok and (match or not canonical)
    print("VERIFY_RESULT", "PASS" if ok else "FAIL")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    data_dir = Path(args.dir)
    built = True
    if args.rebuild:
        for cmd in (["acs_build.py", "--out", str(data_dir)],
                    ["acs_round3_sets.py", "--data", str(data_dir), "--out", str(data_dir)]):
            done = subprocess.run([sys.executable, str(ROOT / "scripts" / cmd[0]), *cmd[1:]])
            print(f"REBUILD {cmd[0]} exit {done.returncode}")
            built = built and done.returncode == 0
    sys.exit(0 if verify(data_dir) and built else 1)


if __name__ == "__main__":
    main()
