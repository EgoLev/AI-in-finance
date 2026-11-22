"""Supplement the v1.0 inventory without changing it or any file it covers."""

import hashlib
import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    final = root / "results/final"
    original = json.loads((final / "artifacts.json").read_text("utf-8"))
    for name, digest in original["sha256"].items():
        assert hashlib.sha256((final / name).read_bytes()).hexdigest() == digest, name
    posthoc = final / "posthoc"
    inventory = {
        p.relative_to(posthoc).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(posthoc.rglob("*"))
        if p.is_file() and p.name != "artifacts.json"
    }
    (posthoc / "artifacts.json").write_text(
        json.dumps(
            {
                "analysis_status": "Post-hoc exploratory (not pre-registered)",
                "original_inventory_sha256": hashlib.sha256(
                    (final / "artifacts.json").read_bytes()
                ).hexdigest(),
                "sha256": inventory,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
