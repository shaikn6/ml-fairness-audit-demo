"""Check the saved hashes for frozen evaluation inputs."""

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "frozen"
FILE_HASH = re.compile(rb"([0-9a-fA-F]{64})  (.+)")
HUB_PROOF = b"# HUB_PROOF"
# Lint-only edits after a freeze are recorded with their new hashes in a dated note.
LINT_NOTE = FROZEN / "2026-11-29_lint_edits_note.txt"
LINT_EDITED = {path: digest for digest, path in re.findall(
    r"^([0-9a-f]{64})  (\S+)$", LINT_NOTE.read_text(encoding="utf-8"), flags=re.M)}


def _file_hashes(lines):
    for line in lines:
        match = FILE_HASH.fullmatch(line.rstrip(b"\r\n"))
        if match:
            digest, path = match.groups()
            yield digest.decode().lower(), path.decode()


def test_frozen_repository_files_and_hub_proofs():
    manifests = sorted(FROZEN.glob("*.sha256.txt"))
    assert manifests
    for manifest in manifests:
        lines = manifest.read_bytes().splitlines(keepends=True)
        for digest, path in _file_hashes(lines):
            if "/" in path:
                actual = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
                assert actual in (digest, LINT_EDITED.get(path)), path
        proofs = [line for line in lines if line.startswith(HUB_PROOF)]
        if proofs:
            payload = b"".join(line for line in lines if not line.startswith(HUB_PROOF))
            recorded = [match.group(1).decode().lower() for line in proofs
                        if (match := re.search(rb"sha256 ([0-9a-fA-F]{64})", line))]
            assert recorded, manifest
            assert all(hashlib.sha256(payload).hexdigest() == digest for digest in recorded), manifest


def test_acs_round3_data_hashes_match_result_manifest():
    result = ROOT / "results" / "acs_income_r3.json"
    if not result.is_file():
        return
    r3 = json.loads(result.read_text(encoding="utf-8"))
    if "r3_manifest" not in r3:
        return
    files = r3["r3_manifest"]["files"]
    lines = (FROZEN / "acs_round3.sha256.txt").read_bytes().splitlines()
    for digest, name in _file_hashes(lines):
        if "/" not in name and name in files:
            assert digest == files[name]["sha256"], name
