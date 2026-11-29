"""Study 5 freeze lock (PROTOCOL section 13).

Hashes PROTOCOL.md and configs/study5.yaml into configs/study5.lock. Freeze A locks the
protocol and the config with an empty `training.tuned` block. Freeze B keeps the protocol
and the config-without-tuned hashes of Freeze A and adds the tuned values. A documented
post-Freeze-B amendment (`--amend-b --decision D-xxx`) may update non-tuned sections while
preserving the Freeze A anchor, full amendment history, and an unchanged `training.tuned`
block. Hashes are taken after normalising CRLF to LF, so a Windows and a Linux checkout
give the same digest (D-100).

    python scripts/study5_lock.py --freeze A                    write/amend Freeze A
    python scripts/study5_lock.py --freeze B                    renew for Freeze B
    python scripts/study5_lock.py --amend-b --decision D-118    post-Freeze-B amendment
    python scripts/study5_lock.py --check                       verify the lock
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


def tuned_sha256(path: Path) -> str:
    """SHA-256 of the parsed `training.tuned` block (canonical JSON)."""
    data = yaml.safe_load(path.read_bytes().decode("utf-8"))
    canonical = json.dumps(
        data["training"]["tuned"], sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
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


def _amendment_entry(previous: dict[str, Any]) -> dict[str, Any]:
    entry: dict[str, Any] = {
        k: previous[k] for k in ("locked_at_utc", "protocol_sha256", "config_sha256")
    }
    if "freeze" in previous:
        entry["freeze"] = previous["freeze"]
    if "config_without_tuned_sha256" in previous:
        entry["config_without_tuned_sha256"] = previous["config_without_tuned_sha256"]
    return entry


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
                _amendment_entry(previous),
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
        record["tuned_sha256"] = tuned_sha256(config)
        if previous.get("amendments"):
            record["amendments"] = list(previous["amendments"])
    lock.write_bytes((json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return record


def amend_freeze_b(
    decision: str,
    protocol: Path = PROTOCOL,
    config: Path = CONFIG,
    lock: Path = LOCK,
    *,
    expected_tuned_sha256: str | None = None,
    historical_amendments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Record a documented post-Freeze-B amendment without changing `training.tuned`."""
    label = decision.strip()
    if not label:
        raise ValueError("post-Freeze-B amendment requires a non-empty --decision label")
    parsed = yaml.safe_load(config.read_bytes().decode("utf-8"))
    if parsed.get("frozen") is not True:
        raise ValueError("set `frozen: true` in the config before locking")
    if not tuned_complete(config):
        raise ValueError("Freeze B requires all eight tuned slots to be filled")
    previous = json.loads(lock.read_text("utf-8"))
    if previous.get("freeze") != "B":
        raise ValueError("post-Freeze-B amendment requires an existing Freeze B lock")
    current_tuned = tuned_sha256(config)
    prev_post = previous.get("post_freeze_b_amendment")
    anchor_tuned = (
        prev_post["freeze_b_tuned_sha256"]
        if isinstance(prev_post, dict) and "freeze_b_tuned_sha256" in prev_post
        else previous.get("tuned_sha256", expected_tuned_sha256)
    )
    if anchor_tuned is None:
        anchor_tuned = current_tuned
    if expected_tuned_sha256 is not None and anchor_tuned != expected_tuned_sha256:
        raise ValueError("expected_tuned_sha256 disagrees with existing Freeze B tuned hash")
    if current_tuned != anchor_tuned:
        raise ValueError("training.tuned changed in a post-Freeze-B amendment")
    hashes = current(protocol, config)
    a = previous["freeze_a"]
    prior_amendments: list[dict[str, Any]] = []
    if historical_amendments:
        prior_amendments.extend(historical_amendments)
    for item in previous.get("amendments", []):
        if item not in prior_amendments:
            prior_amendments.append(item)
    superseded = _amendment_entry(previous)
    if superseded not in prior_amendments:
        prior_amendments.append(superseded)
    record: dict[str, Any] = {
        "amendments": prior_amendments,
        "freeze": "B",
        "freeze_a": a,
        "locked_at_utc": datetime.now(UTC).isoformat(),
        "post_freeze_b_amendment": {
            "decision": label,
            "freeze_b_config_without_tuned_sha256": a["config_without_tuned_sha256"],
            "freeze_b_protocol_sha256": a["protocol_sha256"],
            "freeze_b_tuned_sha256": anchor_tuned,
        },
        "tuned_sha256": current_tuned,
        **hashes,
    }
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
    current_tuned = tuned_sha256(config)
    if "tuned_sha256" in record and record["tuned_sha256"] != current_tuned:
        raise ValueError("lock mismatch: tuned_sha256")
    a = record["freeze_a"]
    if not isinstance(a, dict):
        raise ValueError("invalid Freeze A metadata")
    post = record.get("post_freeze_b_amendment")
    if post is not None:
        if record.get("freeze") != "B":
            raise ValueError("post_freeze_b_amendment is only valid for Freeze B")
        if not isinstance(post, dict) or not str(post.get("decision", "")).strip():
            raise ValueError("invalid post_freeze_b_amendment metadata")
        amendments = record.get("amendments")
        if not isinstance(amendments, list) or not amendments:
            raise ValueError("post-Freeze-B amendment must preserve amendment history")
        if a.get("protocol_sha256") != post.get("freeze_b_protocol_sha256") or a.get(
            "config_without_tuned_sha256"
        ) != post.get("freeze_b_config_without_tuned_sha256"):
            raise ValueError("Freeze A anchor mismatch in post-Freeze-B amendment")
        if current_tuned != post.get("freeze_b_tuned_sha256"):
            raise ValueError("training.tuned differs from Freeze B")
    else:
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
    group.add_argument("--amend-b", action="store_true")
    group.add_argument("--check", action="store_true")
    parser.add_argument("--decision", default="")
    parser.add_argument("--freeze-b-tuned-sha256", default=None)
    args = parser.parse_args(argv)
    try:
        if args.check:
            record = check_lock()
        elif args.amend_b:
            record = amend_freeze_b(args.decision, expected_tuned_sha256=args.freeze_b_tuned_sha256)
        else:
            record = write_lock(args.freeze)
    except (ValueError, OSError, KeyError) as error:
        print(f"study5 lock: {error}", file=sys.stderr)
        return 1
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
