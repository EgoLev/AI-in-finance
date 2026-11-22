"""Publish SHA256 inventory of committed analysis artifacts, excluding the inventory itself."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    folder = ROOT / "results/final"
    # Generated text artifacts must have the same raw bytes in Windows and a fresh Git checkout.
    for path in folder.iterdir():
        if path.suffix in (".csv", ".json", ".md"):
            content = path.read_bytes()
            if b"\r\n" in content:
                path.write_text(
                    content.decode("utf-8").replace("\r\n", "\n"), encoding="utf-8", newline="\n"
                )
    record = {
        "scope": "All committed final analysis inputs and figures; this inventory excluded",
        "sha256": {
            p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name != "artifacts.json"
        },
    }
    (folder / "artifacts.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
