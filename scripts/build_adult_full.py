"""Prepare the full Adult CSV used by the comparison."""

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit.real_data import ADULT_FULL_CSV, build_adult_full  # noqa: E402


def main():
    df = build_adult_full(ADULT_FULL_CSV)
    print(f"Wrote {len(df):,} rows to {ADULT_FULL_CSV}")
    print(f"SHA-256 {hashlib.sha256(ADULT_FULL_CSV.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
