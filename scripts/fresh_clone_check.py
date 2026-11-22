"""Post-hoc exploratory (not pre-registered): local clone, offline uv install, report-only check."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    target = (ROOT / ".repro_check").resolve()
    if target.parent != ROOT.resolve() or target.name != ".repro_check" or target.exists():
        raise ValueError("fresh clone target must be the absent, direct .repro_check child")
    output = ROOT / "results/final/posthoc/fresh_clone.json"
    if output.exists():
        raise FileExistsError("fresh-clone evidence already archived")
    record = {
        "analysis_status": "Post-hoc exploratory (not pre-registered)",
        "source_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "network": "none; local git clone and offline uv using existing repo-local cache",
        "commands": [],
        "success": False,
    }
    cache = ROOT / ".uv-cache"
    commands = [
        (["git", "clone", "--local", "--no-hardlinks", str(ROOT), str(target)], ROOT),
        (
            ["uv", "sync", "--all-extras", "--locked", "--offline", "--cache-dir", str(cache)],
            target,
        ),
        (
            [
                "uv",
                "run",
                "--offline",
                "--cache-dir",
                str(cache),
                "python",
                "scripts/reproduce.py",
                "--report-only",
            ],
            target,
        ),
    ]
    try:
        for command, cwd in commands:
            start = time.perf_counter()
            result = subprocess.run(
                command,
                cwd=cwd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            record["commands"].append(
                {
                    "argv": command,
                    "returncode": result.returncode,
                    "seconds": time.perf_counter() - start,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                }
            )
            print(f"{command[0]} {command[1]}: exit {result.returncode}", flush=True)
            if result.returncode:
                break
        else:
            record["success"] = True
        record["raw_runs_present_in_clone"] = (target / "results/runs").exists()
    finally:
        # Explicit task-authorized cleanup, with a fresh resolved containment/symlink check.
        if target.exists():
            if target.is_symlink() or target.resolve() != ROOT.resolve() / ".repro_check":
                raise ValueError("refusing cleanup outside the explicitly named clone")
            shutil.rmtree(target)
        record["clone_removed"] = not target.exists()
        output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Fresh-clone check:", "PASS" if record["success"] else "FAILED (see archived commands)")


if __name__ == "__main__":
    main()
