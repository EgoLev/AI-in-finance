"""D-100 [human]: the single amended hash in docs/study2/freeze.json is provable from git.

No fits, no sealed data. The commands in D-100 reproduce every number asserted here.
"""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

MANIFEST = "data/snapshot/manifest.json"
OLD_CRLF = "8dbb8a67aa5a720f266b6457368d6204d77eb0c2ce4fad5242602bdbfbb2ea74"
NEW_LF = "a33f6b9a20eb764dc9eafe281177819b87132be0382fc5e0de767a0dee745ebc"
ORIGINAL_FREEZE_SHA = "1a54b0dfb4b99232b5bc6ee360c33a42cf18f8fc0169705f8908cf5f801fbd11"
V2_0 = "c8a569b8c1d5d804b937da54493bb97a6bcc54ba"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def blob(rev: str, name: str) -> bytes:
    return subprocess.check_output(["git", "show", f"{rev}:{name}"])


def test_old_hash_is_the_crlf_form_of_the_lf_blob_in_git():
    freeze = json.loads(Path("docs/study2/freeze.json").read_text("utf-8"))
    stored = blob(freeze["commit"], MANIFEST)
    assert b"\r" not in stored
    assert sha(stored) == NEW_LF
    assert sha(stored.replace(b"\n", b"\r\n")) == OLD_CRLF
    assert blob("HEAD", MANIFEST) == stored


def test_freeze_json_is_the_v2_0_original_with_exactly_that_one_value_replaced():
    original = blob(V2_0, "docs/study2/freeze.json")
    assert sha(original) == ORIGINAL_FREEZE_SHA
    assert original.count(OLD_CRLF.encode()) == 1
    amended = original.replace(OLD_CRLF.encode(), NEW_LF.encode())
    assert Path("docs/study2/freeze.json").read_bytes() == amended
    recorded = json.loads(amended)["data_manifest_sha256"][MANIFEST]
    assert recorded == NEW_LF


def test_working_manifest_matches_the_frozen_hash_when_checked_out_as_lf():
    assert sha(Path(MANIFEST).read_bytes().replace(b"\r\n", b"\n")) == NEW_LF
