"""Auditable confirmation-data seal; metadata and opaque hashing do not decode observations."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pandas as pd
import yaml


class SealedDataError(PermissionError):
    """Confirmation observations require a valid freeze, completed primary and explicit unseal."""


def digest(path: Path) -> str:
    """Hash opaque bytes without loading sealed observations or computing market statistics."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def document(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text("utf-8")))


def timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise SealedDataError("seal timestamps require an explicit timezone")
    return parsed.astimezone(UTC)


def gate_proof(root: Path, step: str, expected: str) -> dict[str, Any]:
    """Validate committed scalar gate evidence; a fresh clone needs no old fitted objects."""
    done = document(root / "docs/study2/evidence" / (step + ".json"))["DONE.json"]
    canonical = (json.dumps(done, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if hashlib.sha256(canonical).hexdigest() != expected or done.get("passed") is not True:
        raise SealedDataError("committed gate evidence differs from the freeze")
    return cast(dict[str, Any], done)


def freeze_proof(root: Path) -> dict[str, Any]:
    """Verify current frozen documents against an ancestor Git commit before any sealed decoding."""
    try:
        proof = document(root / "docs/study2/freeze.json")
        commit = proof["commit"]
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
        )
        for name, key in (
            ("docs/study2/PROTOCOL.md", "protocol_sha256"),
            ("configs/study2/protocol.yaml", "config_sha256"),
        ):
            blob = subprocess.check_output(["git", "show", f"{commit}:{name}"], cwd=root)
            if hashlib.sha256(blob).hexdigest() != proof[key] or digest(root / name) != proof[key]:
                raise SealedDataError("freeze document hash differs from its committed version")
        config = yaml.safe_load((root / "configs/study2/protocol.yaml").read_text("utf-8"))
        if config.get("frozen") is not True:
            raise SealedDataError("Study 2 is not frozen")
        if "source_sha256" in proof:
            if (root / "configs/study2/protocol.lock").read_text("utf-8").strip() != proof[
                "config_sha256"
            ]:
                raise SealedDataError("Study 2 config lock differs")
            for name, expected in proof["source_sha256"].items():
                blob = subprocess.check_output(["git", "show", f"{commit}:{name}"], cwd=root)
                if digest(root / name) != expected or hashlib.sha256(blob).hexdigest() != expected:
                    raise SealedDataError("frozen execution source differs: " + name)
            for name, expected in proof["data_manifest_sha256"].items():
                if digest(root / name) != expected:
                    raise SealedDataError("frozen data manifest differs")
            for step, expected in proof["gates"].items():
                gate_proof(root, step, expected)
        committed = subprocess.check_output(
            ["git", "show", "-s", "--format=%cI", commit], cwd=root, text=True
        ).strip()
        proof["committed_at_utc"] = timestamp(committed).isoformat()
        return proof
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        raise SealedDataError("no valid committed Study 2 freeze") from error


def primary_proof(root: Path, freeze: dict[str, Any]) -> dict[str, Any]:
    """Require a hash-verified primary completion receipt strictly after the freeze commit."""
    try:
        path = root / "results/study2/primary_complete.json"
        proof = document(path)
        artifact = (root / proof["artifact"]).resolve()
        permitted = (root / "results/study2").resolve()
        if permitted not in artifact.parents:
            raise SealedDataError("primary artifact must remain in the Study 2 namespace")
        config = yaml.safe_load((root / "configs/study2/protocol.yaml").read_text("utf-8"))
        variants = config.get("execution", {}).get("variants", ["A1a", "A1b"])
        if (
            proof["status"] != "complete"
            or proof["variants"] != {v: "complete" for v in variants}
            or proof["freeze_commit"] != freeze["commit"]
            or timestamp(proof["completed_at_utc"]) <= timestamp(freeze["committed_at_utc"])
            or digest(artifact) != proof["artifact_sha256"]
        ):
            raise SealedDataError("primary analysis is not complete under this freeze")
        proof["receipt_sha256"] = digest(path)
        return proof
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SealedDataError("no valid completed-primary receipt") from error


def unseal(root: Path, acknowledgement: str) -> Path:
    """Open EWJ after freeze/A1a completion; hash all opaque files, never decode here."""
    if acknowledgement != "K-EWJ-after-primary":
        raise SealedDataError("explicit acknowledgement of EWJ after primary completion required")
    frozen = freeze_proof(root)
    primary = primary_proof(root, frozen)
    now = datetime.now(UTC)
    if now <= timestamp(primary["completed_at_utc"]):
        raise SealedDataError("unseal must occur strictly after primary completion")
    directory = root / "data/study2/sealed_k"
    metadata = document(directory / "manifest.json")
    hashes = {}
    for ticker in ("EWJ", "EWU", "EWC"):
        name = ticker + ".parquet"
        expected = metadata["files"][name]["sha256"]
        if digest(directory / name) != expected:
            raise SealedDataError("sealed acquisition hash changed")
        hashes[name] = expected
    receipt = {
        "universes": ["K-JP"],
        "freeze_commit": frozen["commit"],
        "unsealed_at_utc": now.isoformat(),
        "acknowledgement": acknowledgement,
        "primary_completion_sha256": primary["receipt_sha256"],
        "manifest_sha256": digest(directory / "manifest.json"),
        "sealed_sha256": hashes,
    }
    target = root / "data/study2/unseal.json"
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(receipt, indent=2) + "\n")
    return target


def load_confirmation(root: Path, ticker: str) -> pd.DataFrame:
    """Decode K only after revalidating the committed freeze and explicit opening receipt."""
    if ticker != "EWJ":
        raise SealedDataError("EWU/EWC remain sealed and unused under D-060")
    try:
        frozen = freeze_proof(root)
        primary = primary_proof(root, frozen)
        receipt = document(root / "data/study2/unseal.json")
        directory = root / "data/study2/sealed_k"
        name = ticker + ".parquet"
        if (
            receipt["freeze_commit"] != frozen["commit"]
            or receipt["universes"] != ["K-JP"]
            or receipt["acknowledgement"] != "K-EWJ-after-primary"
            or timestamp(receipt["unsealed_at_utc"]) <= timestamp(primary["completed_at_utc"])
            or timestamp(receipt["unsealed_at_utc"]) > datetime.now(UTC)
            or receipt["primary_completion_sha256"] != primary["receipt_sha256"]
            or digest(directory / "manifest.json") != receipt["manifest_sha256"]
            or digest(directory / name) != receipt["sealed_sha256"][name]
            or any(
                digest(directory / (market + ".parquet"))
                != receipt["sealed_sha256"][market + ".parquet"]
                for market in ("EWJ", "EWU", "EWC")
            )
        ):
            raise SealedDataError("confirmation receipt/hash/order mismatch")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SealedDataError("confirmation remains sealed") from error
    return pd.read_parquet(directory / name)
