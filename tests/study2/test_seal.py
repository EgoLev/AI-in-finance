"""Sealed data deny decoding until a real Git freeze and explicit later opening; synthetic only."""

import hashlib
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


def frozen_fixture(root, variants=None):
    protocol = root / "docs/study2/PROTOCOL.md"
    config = root / "configs/study2/protocol.yaml"
    configuration = "frozen: true\n"
    if variants is not None:
        configuration += "execution:\n  variants: [" + ", ".join(variants) + "]\n"
    for path, content in ((protocol, "FROZEN synthetic fixture\n"), (config, configuration)):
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
    sealed = root / "data/study2/sealed_k"
    sealed.mkdir(parents=True)
    files = {}
    for ticker in ("EWJ", "EWU", "EWC"):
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
            variants={v: "complete" for v in (variants or ("A1a", "A1b"))},
            freeze_commit=sha,
            completed_at_utc="2000-01-02T00:00:00+00:00",
            artifact="results/study2/primary_summary.json",
            artifact_sha256=digest(artifact),
        ),
    )


def test_real_confirmation_access_follows_explicit_unseal_without_decoding(monkeypatch):
    class AuthorizedDecoderReached(Exception):
        pass

    def forbidden(*args, **kwargs):
        raise AuthorizedDecoderReached("no observations are decoded by this test")

    monkeypatch.setattr(pd, "read_parquet", forbidden)
    for ticker in ("EWU", "EWC"):
        with pytest.raises(SealedDataError):
            load_confirmation(Path.cwd(), ticker)
    # Human-opened EWJ must pass every original proof before reaching the mocked decoder.
    expected = (
        AuthorizedDecoderReached if Path("data/study2/unseal.json").exists() else SealedDataError
    )
    with pytest.raises(expected):
        load_confirmation(Path.cwd(), "EWJ")


def test_freeze_alone_cannot_unseal_or_decode(tmp_path, monkeypatch):
    frozen_fixture(tmp_path)
    calls = []
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: calls.append(a))
    with pytest.raises(SealedDataError):
        load_confirmation(tmp_path, "EWJ")
    with pytest.raises(SealedDataError):
        unseal(tmp_path, "not-acknowledged")
    assert not calls


def test_valid_explicit_unseal_and_changed_data_denied(tmp_path, monkeypatch):
    frozen_fixture(tmp_path)
    receipt = unseal(tmp_path, "K-EWJ-after-primary")
    assert receipt.exists()
    # The only successful decoder call in this file is for synthetic fixture bytes.
    pd.testing.assert_frame_equal(
        load_confirmation(tmp_path, "EWJ"), pd.DataFrame({"Close": [1.0, 2.0]})
    )
    calls = []
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: calls.append(a))
    (tmp_path / "data/study2/sealed_k/EWJ.parquet").write_bytes(b"changed synthetic file")
    with pytest.raises(SealedDataError):
        load_confirmation(tmp_path, "EWJ")
    assert not calls


def test_tampered_or_premature_proofs_never_decode(tmp_path, monkeypatch):
    frozen_fixture(tmp_path)
    receipt = unseal(tmp_path, "K-EWJ-after-primary")
    protected = [
        "configs/study2/protocol.yaml",
        "docs/study2/freeze.json",
        "results/study2/primary_complete.json",
        "data/study2/sealed_k/manifest.json",
        "data/study2/sealed_k/EWC.parquet",
        "data/study2/unseal.json",
    ]
    baseline = {name: (tmp_path / name).read_bytes() for name in protected}
    calls = []
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: calls.append(a))
    # One real temporary Git freeze suffices: restore all fixture bytes before each fault.
    for fault in (
        "config",
        "commit",
        "primary",
        "early",
        "future",
        "manifest",
        "A1b",
        "other_market",
    ):
        for name, raw in baseline.items():
            (tmp_path / name).write_bytes(raw)
        if fault == "config":
            (tmp_path / "configs/study2/protocol.yaml").write_text(
                "frozen: false\n", encoding="utf-8"
            )
        elif fault == "commit":
            path = tmp_path / "docs/study2/freeze.json"
            value = json.loads(path.read_text("utf-8"))
            value["commit"] = "0" * 40
            write_json(path, value)
        elif fault == "primary":
            (tmp_path / "results/study2/primary_complete.json").unlink()
        elif fault == "manifest":
            write_json(tmp_path / "data/study2/sealed_k/manifest.json", {"files": {}})
        elif fault == "A1b":
            path = tmp_path / "results/study2/primary_complete.json"
            value = json.loads(path.read_text("utf-8"))
            value["variants"]["A1b"] = "unexecuted"
            write_json(path, value)
        elif fault == "other_market":
            (tmp_path / "data/study2/sealed_k/EWC.parquet").write_bytes(b"changed other fixture")
        else:
            value = json.loads(receipt.read_text("utf-8"))
            value["unsealed_at_utc"] = (
                "1999-01-01T00:00:00+00:00" if fault == "early" else "2999-01-01T00:00:00+00:00"
            )
            write_json(receipt, value)
        with pytest.raises(SealedDataError):
            load_confirmation(tmp_path, "EWJ")
        assert not calls, fault


def test_d066_requires_a1a_only_and_keeps_ewu_ewc_sealed(tmp_path):
    frozen_fixture(tmp_path, variants=("A1a",))
    receipt = unseal(tmp_path, "K-EWJ-after-primary")
    assert receipt.exists()
    pd.testing.assert_frame_equal(
        load_confirmation(tmp_path, "EWJ"), pd.DataFrame({"Close": [1.0, 2.0]})
    )
    for ticker in ("EWU", "EWC"):
        with pytest.raises(SealedDataError):
            load_confirmation(tmp_path, ticker)


def test_canonical_gate_export_is_readable_without_raw_fit_outputs():
    from aatc.study2.seal import gate_proof

    for step in ("controls-A1a-D066", "A1a-calibration", "controls-A1a-selected"):
        exported = json.loads(Path(f"docs/study2/evidence/{step}.json").read_text("utf-8"))
        canonical = (json.dumps(exported["DONE.json"], indent=2, sort_keys=True) + "\n").encode()
        expected = hashlib.sha256(canonical).hexdigest()
        assert gate_proof(Path.cwd(), step, expected)["passed"]
        # Fresh clones intentionally have no raw fit outputs; these committed exports suffice.
        with pytest.raises(SealedDataError, match="gate evidence differs"):
            gate_proof(Path.cwd(), step, "0" * 64)
