"""Freeze B helper: select the tuned recipes from the finished `tuning` run (PROTOCOL section 13).

    python scripts/study5_freeze_b.py          print the selected recipes and boundary flags
    python scripts/study5_freeze_b.py --apply  write them into `training.tuned` of the config
                                               and renew configs/study5.lock as Freeze B

Only the `tuning` and `tuning_ext` runs (data up to 1989) are read. The lock script
refuses the renewal if anything outside `training.tuned` or the protocol differs from Freeze A.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aatc.study5.config import load_config  # noqa: E402
from aatc.study5.tuning import render_yaml, summarise  # noqa: E402

CONFIG = ROOT / "configs" / "study5.yaml"
RUN_DIR = ROOT / "results" / "study5" / "runs" / "tuning"


def _replace_tuned_block(text: str, block: str) -> str:
    """Replace the lines of `  tuned:` and its indented slots, keeping the file's line endings."""
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line == "  tuned:")
    end = start + 1
    while end < len(lines) and lines[end].startswith("    "):
        end += 1
    new_lines = lines[:start] + block.rstrip("\n").split("\n") + lines[end:]
    return newline.join(new_lines) + (newline if text.endswith(("\n", "\r\n")) else "")


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    config = load_config(CONFIG)
    result = summarise(RUN_DIR, config)
    block = render_yaml(result["tuned"])
    sys.stdout.write(
        f"extension tasks (selected from tuning_ext): {list(config.training.extension_tasks)}\n"
    )
    sys.stdout.write(block)
    sys.stdout.write("A1 validation by rho:\n")
    for rho, row in result["rho_table"].items():
        sys.stdout.write(f"  {rho}: {row}\n")
    flagged = [task for task, hit in result["boundary"].items() if hit]
    sys.stdout.write(f"boundary (best checkpoint at the largest epoch): {flagged or 'none'}\n")
    if not args.apply:
        return 0
    text = CONFIG.read_bytes().decode("utf-8")
    CONFIG.write_bytes(_replace_tuned_block(text, block).encode("utf-8"))
    spec = importlib.util.spec_from_file_location(
        "study5_lock_tool", ROOT / "scripts/study5_lock.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["study5_lock_tool"] = module
    spec.loader.exec_module(module)
    module.write_lock("B")
    sys.stdout.write("Freeze B written to configs/study5.yaml and configs/study5.lock\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
