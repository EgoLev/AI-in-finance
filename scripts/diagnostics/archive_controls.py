"""Preserve a complete single-run control/exclusion report, refusing to overwrite evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from aatc.config import load_protocol, protocol_sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pytest-exit-code", type=int, required=True)
    parser.add_argument("--wall-seconds", type=float, required=True)
    parser.add_argument(
        "--wall-scope", choices=("control-file", "full-suite"), default="control-file"
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    artifact = Path(
        ".pytest_tmp/tests_integration_test_controls_py__test_control_eligibility/control.json"
    )
    report = json.loads(artifact.read_text(encoding="utf-8"))
    config = load_protocol()
    report.update(
        {
            "protocol_sha256": protocol_sha256(),
            "protocol": config.model_dump(mode="json", by_alias=True),
            "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "pytest_exit_code": args.pytest_exit_code,
            "wall_seconds": args.wall_seconds,
            "wall_scope": args.wall_scope,
            "source_sha256": {
                str(path).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
                for root in (Path("src/aatc"), Path("tests/integration"))
                for path in sorted(root.rglob("*.py"))
            },
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {
                "included": report["included"],
                "excluded": report["excluded"],
                "hard_stops": report["hard_stops"],
            }
        )
    )


if __name__ == "__main__":
    main()
