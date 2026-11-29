"""Select Family L recipes from `tuning_l` (data <= 1989) and apply Freeze L-B (D-119).

Dry-run (default): prints the selected recipes, validation tables, and rendered YAML block.
Apply (`--apply`): updates `configs/study5_family_l.yaml` (`version: "5.0-family-l-b"`, `tuned:`)
and renews `configs/study5_family_l.lock` to Freeze L-B. Never reads any data after 1989.

Usage: python scripts/study5_freeze_l.py [--apply]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from aatc.study5 import provenance, runs
from aatc.study5.config import load_config
from aatc.study5.family_l import render_family_l_tuned_yaml, summarise_tuning_l
from aatc.study5.family_l_config import (
    FAMILY_L_CONFIG_PATH,
    FAMILY_L_LOCK_PATH,
    FAMILY_L_PROTOCOL_PATH,
    load_family_l_config,
    verify_family_l_freeze,
)
from aatc.study5.runner import validate_l_environment
from aatc.study5.tasks import CONFIG_PATH


def _lock_tool(root: Path) -> Any:
    path = root / "scripts" / "study5_family_l_lock.py"
    spec = importlib.util.spec_from_file_location("study5_family_l_lock_tool", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def apply_freeze_l(
    root: str | Path = ".",
    run_dir: str | Path | None = None,
    *,
    apply: bool = False,
) -> dict[str, Any]:
    """Summarise `tuning_l` and optionally write Freeze L-B into YAML and lock."""
    base = Path(root)
    core_cfg = load_config(base / CONFIG_PATH)
    l_cfg = load_family_l_config(base / FAMILY_L_CONFIG_PATH)
    folder = Path(run_dir) if run_dir is not None else base / "results/study5/runs/tuning_l"
    l_lock = verify_family_l_freeze(
        base / FAMILY_L_CONFIG_PATH,
        base / FAMILY_L_PROTOCOL_PATH,
        base / FAMILY_L_LOCK_PATH,
    )
    if not provenance.last_session_completed(folder):
        raise ValueError("Freeze L-B requires a completed last tuning_l session")
    if l_lock["freeze"] == "LA":
        spec = runs.tuning_l_run(base)
        manifest = provenance.validate_run(
            folder,
            spec.units,
            {
                "config_hash": spec.config_hash,
                "scratch": False,
                "protocol_hash": spec.protocol_hash,
                "input_hashes": spec.input_hashes,
                "lock_sha256": spec.lock_hash,
                **spec.extra_binding,
            },
        )
        validate_l_environment(manifest, spec.env_lock_sha256)
    summary = summarise_tuning_l(folder, l_cfg, core_cfg)
    yaml_block = render_family_l_tuned_yaml(summary["tuned"])
    if apply:
        cfg_path = base / FAMILY_L_CONFIG_PATH
        lock_path = base / FAMILY_L_LOCK_PATH
        proto_path = base / FAMILY_L_PROTOCOL_PATH
        raw_bytes = cfg_path.read_bytes()
        text = raw_bytes.decode("utf-8").replace("\r\n", "\n")
        marker = "\ntuned:\n"
        if marker not in text:
            raise ValueError("cannot locate `tuned:` block in study5_family_l.yaml")
        head, _ = text.split(marker, 1)
        head = head.replace('version: "5.0-family-l-a"', 'version: "5.0-family-l-b"', 1)
        updated = head + "\n" + yaml_block
        tool = _lock_tool(base)
        existing = json.loads(lock_path.read_text("utf-8"))
        if existing.get("freeze") == "LB":
            if updated != text:
                raise ValueError(
                    "Freeze LB is already written; refusing to modify study5_family_l.yaml"
                )
            summary["lock"] = tool.check_lock(proto_path, cfg_path, lock_path)
        else:
            if existing.get("freeze") != "LA":
                raise ValueError("Freeze LB transition requires an existing Freeze LA lock")
            proposed = updated.encode("utf-8")
            record = tool.write_lock(
                "LB",
                proto_path,
                cfg_path,
                lock_path,
                config_bytes=proposed,
                write=False,
            )
            cfg_path.write_bytes(proposed)
            lock_path.write_bytes(
                (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
            )
            summary["lock"] = record
    summary["yaml"] = yaml_block
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    try:
        out = apply_freeze_l(args.root, args.run_dir, apply=args.apply)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"study5 freeze-l: {error}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
