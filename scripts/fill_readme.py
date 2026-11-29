"""Paste each results file between its <!-- BEGIN name --> / <!-- END name --> markers in README.md."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(root=ROOT):
    readme = (root / "README.md").read_text(encoding="utf-8")

    def fill(match):
        name = match.group(1)
        body = (root / name).read_text(encoding="utf-8").strip()
        return f"<!-- BEGIN {name} -->\n{body}\n<!-- END {name} -->"

    readme = re.sub(r"<!-- BEGIN (\S+) -->.*?<!-- END \1 -->", fill, readme, flags=re.S)
    (root / "README.md").write_text(readme, encoding="utf-8")
    print("README.md")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
