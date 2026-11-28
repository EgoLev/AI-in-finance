"""Study 5 Family L freeze lock (docs/study5/PROTOCOL_FAMILY_L.md, D-119).

Hashes PROTOCOL_FAMILY_L.md and configs/study5_family_l.yaml into configs/study5_family_l.lock.
Freeze L-A locks the Family L design with an empty `tuned` block. Freeze L-B keeps the protocol
and config-without-tuned hashes of Freeze L-A and adds the tuned L1-L3 recipes (data <= 1989).
Hashes normalise CRLF to LF (D-100).

    python scripts/study5_family_l_lock.py --freeze LA    write/amend Freeze L-A
    python scripts/study5_family_l_lock.py --freeze LB    validate tuning_l and apply Freeze L-B
    python scripts/study5_family_l_lock.py --check        verify the lock against the files
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

PROTOCOL = Path("docs/study5/PROTOCOL_FAMILY_L.md")
CONFIG = Path("configs/study5_family_l.yaml")
LOCK = Path("configs/study5_family_l.lock")
L_TASKS = ("L1", "L2", "L3")


def _bytes(source: Path | bytes) -> bytes:
    return source if isinstance(source, bytes) else source.read_bytes()


def file_sha256(path: Path | bytes) -> str:
    """SHA-256 of the file bytes with CRLF normalised to LF."""
    return hashlib.sha256(_bytes(path).replace(b"\r\n", b"\n")).hexdigest()


def config_without_tuned_sha256(path: Path | bytes) -> str:
    """SHA-256 of parsed config with `tuned` and `version` removed (canonical JSON)."""
    data = yaml.safe_load(_bytes(path).decode("utf-8"))
    data.pop("tuned", None)
    data.pop("version", None)
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def tuned_sha256(path: Path | bytes) -> str:
    """SHA-256 of the parsed `tuned` block (canonical JSON)."""
    data = yaml.safe_load(_bytes(path).decode("utf-8"))
    canonical = json.dumps(data["tuned"], sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def tuned_complete(path: Path | bytes) -> bool:
    tuned = yaml.safe_load(_bytes(path).decode("utf-8"))["tuned"]
    return all(
        tuned.get(task) is not None and all(v is not None for v in tuned[task].values())
        for task in L_TASKS
    )


def tuned_empty(path: Path | bytes) -> bool:
    tuned = yaml.safe_load(_bytes(path).decode("utf-8"))["tuned"]
    return all(v is None for task in tuned.values() for v in task.values())


def current(protocol: Path = PROTOCOL, config: Path | bytes = CONFIG) -> dict[str, str]:
    return {
        "protocol_sha256": file_sha256(protocol),
        "config_sha256": file_sha256(config),
        "config_without_tuned_sha256": config_without_tuned_sha256(config),
    }


def _amendment_entry(previous: dict[str, Any]) -> dict[str, Any]:
    return {
        k: previous[k]
        for k in (
            "freeze",
            "locked_at_utc",
            "protocol_sha256",
            "config_sha256",
            "config_without_tuned_sha256",
        )
        if k in previous
    }


def write_lock(
    freeze: str,
    protocol: Path = PROTOCOL,
    config: Path = CONFIG,
    lock: Path = LOCK,
    *,
    config_bytes: bytes | None = None,
    write: bool = True,
) -> dict[str, Any]:
    """Validate the complete proposed record before optionally publishing it."""
    if freeze not in ("LA", "LB"):
        raise ValueError("freeze must be LA or LB")
    source = config if config_bytes is None else config_bytes
    parsed = yaml.safe_load(_bytes(source).decode("utf-8"))
    if parsed.get("frozen") is not True:
        raise ValueError("set `frozen: true` in the Family L config before locking")
    hashes = current(protocol, source)
    record: dict[str, Any] = {
        "freeze": freeze,
        "locked_at_utc": datetime.now(UTC).isoformat(),
        **hashes,
    }
    if freeze == "LA":
        if not tuned_empty(source):
            raise ValueError("Freeze LA requires an empty tuned block")
        if lock.exists():
            previous = json.loads(lock.read_text("utf-8"))
            if previous["freeze"] != "LA":
                raise ValueError("Freeze LB is written; Freeze LA can no longer be amended")
            record["amendments"] = [*previous.get("amendments", []), _amendment_entry(previous)]
        record["freeze_la"] = {
            k: hashes[k] for k in ("protocol_sha256", "config_without_tuned_sha256")
        }
    else:
        previous = json.loads(lock.read_text("utf-8"))
        if previous.get("freeze") == "LB":
            if config_bytes is not None and config_bytes.replace(
                b"\r\n", b"\n"
            ) != config.read_bytes().replace(b"\r\n", b"\n"):
                raise ValueError("Freeze LB is already written; refusing proposed config changes")
            try:
                verified = check_lock(protocol, config, lock)
            except ValueError as error:
                raise ValueError(
                    "Freeze LB is already written; tuned slots and locked files cannot be modified"
                ) from error
            return verified
        if previous.get("freeze") != "LA":
            raise ValueError("Freeze LB requires an existing Freeze LA lock")
        la = previous["freeze_la"]
        if hashes["protocol_sha256"] != la["protocol_sha256"]:
            raise ValueError("the Family L protocol changed after Freeze LA")
        if hashes["config_without_tuned_sha256"] != la["config_without_tuned_sha256"]:
            raise ValueError("the Family L config changed outside tuned after Freeze LA")
        if not tuned_complete(source):
            raise ValueError("Freeze LB requires all three Family L tuned slots (L1, L2, L3)")
        record["freeze_la"] = la
        record["tuned_sha256"] = tuned_sha256(source)
        amendments = list(previous.get("amendments", []))
        amendments.append(_amendment_entry(previous))
        record["amendments"] = amendments
    if write:
        lock.write_bytes((json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return record


def check_lock(
    protocol: Path = PROTOCOL, config: Path = CONFIG, lock: Path = LOCK
) -> dict[str, Any]:
    record = json.loads(lock.read_text("utf-8"))
    hashes = current(protocol, config)
    for key, value in hashes.items():
        if record[key] != value:
            raise ValueError(f"Family L lock mismatch: {key}")
    if "tuned_sha256" in record and record["tuned_sha256"] != tuned_sha256(config):
        raise ValueError("Family L lock mismatch: tuned_sha256")
    la = record["freeze_la"]
    if not isinstance(la, dict):
        raise ValueError("invalid Freeze LA metadata")
    if hashes["protocol_sha256"] != la["protocol_sha256"]:
        raise ValueError("the Family L protocol differs from Freeze LA")
    if hashes["config_without_tuned_sha256"] != la["config_without_tuned_sha256"]:
        raise ValueError("the Family L config differs from Freeze LA outside tuned")
    if yaml.safe_load(config.read_bytes().decode("utf-8")).get("frozen") is not True:
        raise ValueError("the locked Family L config is not marked frozen")
    if record["freeze"] == "LB" and not tuned_complete(config):
        raise ValueError("Freeze LB requires all Family L tuned slots")
    if record["freeze"] == "LA" and not tuned_empty(config):
        raise ValueError("Freeze LA requires an empty tuned block")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", choices=("LA", "LB"))
    group.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.freeze == "LB":
            path = Path(__file__).with_name("study5_freeze_l.py")
            spec = importlib.util.spec_from_file_location("validated_freeze_l", path)
            if spec is None or spec.loader is None:
                raise ValueError(f"cannot load validated freezer: {path}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            record = module.apply_freeze_l(apply=True)["lock"]
        else:
            record = check_lock() if args.check else write_lock(args.freeze)
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        print(f"study5 family-l lock: {error}", file=sys.stderr)
        return 1
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
