"""Splice the generated tables (out/tables.md) into the report template (report_template.md)."""

from __future__ import annotations

import re
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]
tables = (here / "out" / "tables.md").read_text("utf-8")
blocks: dict[str, str] = {}
for part in re.split(r"(?m)^(?=### T-)", tables):
    m = re.match(r"### (T-[A-Z0-9]+) ", part)
    if m:
        blocks[m.group(1)] = part.strip()
text = (here / "report_template.md").read_text("utf-8")
text = re.sub(r"<<(T-[A-Z0-9]+)>>", lambda m: blocks[m.group(1)], text)
assert "<<" not in text
(root / "docs" / "study2" / "audit-claude.md").write_text(text, "utf-8", newline="\n")
print("written", len(text))
