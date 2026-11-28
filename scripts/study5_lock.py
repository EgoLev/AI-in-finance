"""Study 5 freeze lock (PROTOCOL section 13).

Hashes PROTOCOL.md and configs/study5.yaml into configs/study5.lock. Freeze A locks the
protocol and the config with an empty `training.tuned` block. Freeze B keeps the protocol
and the config-without-tuned hashes of Freeze A and adds the tuned values. Hashes are taken
after normalising CRLF to LF, so a Windows and a Linux checkout give the same digest (D-100).

    python scripts/study5_lock.py --freeze A      write the lock for Freeze A (again = amend)
    python scripts/study5_lock.py --freeze B      renew it for Freeze B (eight tuned slots filled)
    python scripts/study5_lock.py --check         verify the lock against the files
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

PROTOCOL = Path("docs/study5/PROTOCOL.md")
CONFIG = Path("configs/study5.yaml")
LOCK = Path("configs/study5.lock")
TUNED_TASKS = ("A1", "F1", "M1", "M2", "M3", "M4", "M5a", "M5b")


def file_sha256(path: Path) -> str:
    """SHA-256 of the file bytes with CRLF normalised to LF."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def config_without_tuned_sha256(path: Path) -> str:
    """SHA-256 of the parsed config with `training.tuned` removed (canonical JSON)."""
    data = yaml.safe_load(path.read_bytes().decode("utf-8"))
    data["training"].pop("tuned", None)
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def tuned_complete(path: Path) -> bool:
    tuned = yaml.safe_load(path.read_bytes().decode("utf-8"))["training"]["tuned"]
    return all(
        tuned.get(task) is not None and all(v is not None for v in tuned[task].values())
        for task in TUNED_TASKS
    )


def tuned_empty(path: Path) -> bool:
    tuned = yaml.safe_load(path.read_bytes().decode("utf-8"))["training"]["tuned"]
    return all(v is None for task in tuned.values() for v in task.values())


def current(protocol: Path = PROTOCOL, config: Path = CONFIG) -> dict[str, str]:
    return {
        "protocol_sha256": file_sha256(protocol),
        "config_sha256": file_sha256(config),
        "config_without_tuned_sha256": config_without_tuned_sha256(config),
    }


def write_lock(
    freeze: str, protocol: Path = PROTOCOL, config: Path = CONFIG, lock: Path = LOCK
) -> dict[str, Any]:
    if freeze not in ("A", "B"):
        raise ValueError("freeze must be A or B")
    parsed = yaml.safe_load(config.read_bytes().decode("utf-8"))
    if parsed.get("frozen") is not True:
        raise ValueError("set `frozen: true` in the config before locking")
    hashes = current(protocol, config)
    record: dict[str, Any] = {
        "freeze": freeze,
        "locked_at_utc": datetime.now(UTC).isoformat(),
        **hashes,
    }
    if freeze == "A":
        if not tuned_empty(config):
            raise ValueError("Freeze A requires an empty training.tuned block")
        if lock.exists():
            # Amendment of Freeze A before Freeze B (D-109): the superseded hashes stay in the lock.
            previous = json.loads(lock.read_text("utf-8"))
            if previous["freeze"] != "A":
                raise ValueError("Freeze B is written; Freeze A can no longer be amended")
            record["amendments"] = [
                *previous.get("amendments", []),
                {k: previous[k] for k in ("locked_at_utc", "protocol_sha256", "config_sha256")},
            ]
        record["freeze_a"] = {
            k: hashes[k] for k in ("protocol_sha256", "config_without_tuned_sha256")
        }
    else:
        previous = json.loads(lock.read_text("utf-8"))
        a = previous["freeze_a"]
        if hashes["protocol_sha256"] != a["protocol_sha256"]:
            raise ValueError("the protocol changed after Freeze A")
        if hashes["config_without_tuned_sha256"] != a["config_without_tuned_sha256"]:
            raise ValueError("the config changed outside training.tuned after Freeze A")
        if not tuned_complete(config):
            raise ValueError("Freeze B requires all eight tuned slots to be filled")
        record["freeze_a"] = a
    lock.write_bytes((json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return record


def check_lock(
    protocol: Path = PROTOCOL, config: Path = CONFIG, lock: Path = LOCK
) -> dict[str, Any]:
    record = json.loads(lock.read_text("utf-8"))
    hashes = current(protocol, config)
    for key, value in hashes.items():
        if record[key] != value:
            raise ValueError(f"lock mismatch: {key}")
    a = record["freeze_a"]
    if hashes["protocol_sha256"] != a["protocol_sha256"]:
        raise ValueError("the protocol differs from Freeze A")
    if hashes["config_without_tuned_sha256"] != a["config_without_tuned_sha256"]:
        raise ValueError("the config differs from Freeze A outside training.tuned")
    if yaml.safe_load(config.read_bytes().decode("utf-8")).get("frozen") is not True:
        raise ValueError("the locked config is not marked frozen")
    if record["freeze"] == "B" and not tuned_complete(config):
        raise ValueError("Freeze B requires all tuned slots")
    if record["freeze"] == "A" and not tuned_empty(config):
        raise ValueError("Freeze A requires an empty tuned block")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", choices=("A", "B"))
    group.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    try:
        record = check_lock() if args.check else write_lock(args.freeze)
    except (ValueError, OSError, KeyError) as error:
        print(f"study5 lock: {error}", file=sys.stderr)
        return 1
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
