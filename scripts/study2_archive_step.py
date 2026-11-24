"""Read-only export of completed/blocked Study2 unit metadata; never fit or decode observations."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from aatc.study2.artifacts import publish_json
from aatc.study2.runner import records, status
from aatc.study2.seal import digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step")
    args = parser.parse_args()
    root = Path.cwd()
    folder = root / "results/study2/runs" / args.step
    state = status(root, args.step)
    if state["state"] not in ("complete", "blocked"):
        raise ValueError("step must finish or block before archival")
    evidence = dict(
        archived_at_utc=datetime.now(UTC).isoformat(),
        status=state,
        units=records(folder),
        manifest_sha256=digest(folder / "manifest.json"),
        sessions=[
            dict(
                start=json.loads(p.read_text("utf-8")),
                end=json.loads((p.parent / "end.json").read_text("utf-8"))
                if (p.parent / "end.json").exists()
                else None,
            )
            for p in (folder / "sessions").glob("*/start.json")
        ],
    )
    for name in ("DONE.json", "BLOCKED.json"):
        if (folder / name).exists():
            evidence[name] = json.loads((folder / name).read_text("utf-8"))
    target = root / "docs/study2/evidence" / (args.step + ".json")
    publish_json(target, evidence)
    print(f"Exported {args.step} metadata/hash evidence to {target.relative_to(root)}")


if __name__ == "__main__":
    main()
