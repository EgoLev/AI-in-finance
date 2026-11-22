"""Sealed data deny decoding until a real Git freeze and explicit later opening; synthetic only."""

import json
import os
import stat
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from aatc.study2.seal import SealedDataError, digest, load_confirmation, unseal

pytestmark = pytest.mark.leakage


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8", newline="\n")


def frozen_fixture(root):
    protocol = root / "docs/study2/PROTOCOL.md"
    config = root / "configs/study2/protocol.yaml"
    for path, content in ((protocol, "FROZEN synthetic fixture\n"), (config, "frozen: true\n")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
    subprocess.run(["git", "init", "--quiet", str(root)], check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True, capture_output=True)
    env = {
        **os.environ,
        "GIT_AUTHOR_DATE": "2000-01-01T00:00:00+00:00",
        "GIT_COMMITTER_DATE": "2000-01-01T00:00:00+00:00",
    }
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "synthetic freeze",
        ],
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
    )
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    # Git objects are read-only on Windows; leave this fixture compatible with tmp_path cleanup.
    for path in (root / ".git").rglob("*"):
        if path.is_file():
            path.chmod(path.stat().st_mode | stat.S_IWRITE)
    write_json(
        root / "docs/study2/freeze.json",
        dict(commit=sha, protocol_sha256=digest(protocol), config_sha256=digest(config)),
    )
    sealed = root / "data/study2/sealed"
    sealed.mkdir(parents=True)
    files = {}
    for ticker in ("EFA", "EEM"):
        path = sealed / f"{ticker}.parquet"
        pd.DataFrame({"Close": [1.0, 2.0]}).to_parquet(path)
        files[path.name] = {"sha256": digest(path)}
    write_json(sealed / "manifest.json", {"files": files})
    artifact = root / "results/study2/primary_summary.json"
    write_json(artifact, {"synthetic": True})
    write_json(
        root / "results/study2/primary_complete.json",
        dict(
            status="complete",
            freeze_commit=sha,
            completed_at_utc="2000-01-02T00:00:00+00:00",
            artifact="results/study2/primary_summary.json",
            artifact_sha256=digest(artifact),
        ),
    )


def test_real_study2_is_still_sealed_without_decoding(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("decoder reached sealed observations")

    monkeypatch.setattr(pd, "read_parquet", forbidden)
    for ticker in ("EFA", "EEM"):
        with pytest.raises(SealedDataError):
            load_confirmation(Path.cwd(), ticker)
    assert not Path("data/study2/unseal.json").exists()


def test_freeze_alone_cannot_unseal_or_decode(tmp_path, monkeypatch):
    frozen_fixture(tmp_path)
    calls = []
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: calls.append(a))
    with pytest.raises(SealedDataError):
        load_confirmation(tmp_path, "EFA")
    with pytest.raises(SealedDataError):
        unseal(tmp_path, "not-acknowledged")
    assert not calls


def test_valid_explicit_unseal_and_changed_data_denied(tmp_path, monkeypatch):
    frozen_fixture(tmp_path)
    receipt = unseal(tmp_path, "E1-and-E2-after-primary")
    assert receipt.exists()
    # The only successful decoder call in this file is for synthetic fixture bytes.
    pd.testing.assert_frame_equal(
        load_confirmation(tmp_path, "EFA"), pd.DataFrame({"Close": [1.0, 2.0]})
    )
    calls = []
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: calls.append(a))
    (tmp_path / "data/study2/sealed/EFA.parquet").write_bytes(b"changed synthetic file")
    with pytest.raises(SealedDataError):
        load_confirmation(tmp_path, "EFA")
    assert not calls


@pytest.mark.parametrize("fault", ["config", "commit", "primary", "early", "future", "manifest"])
def test_tampered_or_premature_proofs_never_decode(tmp_path, monkeypatch, fault):
    frozen_fixture(tmp_path)
    receipt = unseal(tmp_path, "E1-and-E2-after-primary")
    if fault == "config":
        (tmp_path / "configs/study2/protocol.yaml").write_text("frozen: false\n", encoding="utf-8")
    elif fault == "commit":
        path = tmp_path / "docs/study2/freeze.json"
        value = json.loads(path.read_text("utf-8"))
        value["commit"] = "0" * 40
        write_json(path, value)
    elif fault == "primary":
        (tmp_path / "results/study2/primary_complete.json").unlink()
    elif fault == "manifest":
        write_json(tmp_path / "data/study2/sealed/manifest.json", {"files": {}})
    else:
        value = json.loads(receipt.read_text("utf-8"))
        value["unsealed_at_utc"] = (
            "1999-01-01T00:00:00+00:00" if fault == "early" else "2999-01-01T00:00:00+00:00"
        )
        write_json(receipt, value)
    calls = []
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: calls.append(a))
    with pytest.raises(SealedDataError):
        load_confirmation(tmp_path, "EEM")
    assert not calls
