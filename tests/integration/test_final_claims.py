"""Check each numeric occurrence in the final summary against saved research evidence."""

import csv
import json
import re
from collections import Counter
from decimal import Decimal
from functools import cache
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "docs/FINAL.md"
REGISTRY = ROOT / "docs/final_claims.json"

FENCES = re.compile(r"(?ms)^ {0,3}(\x60{3,}|~{3,})[^\n]*\n.*?(?:^ {0,3}\1[\x60~]*[ \t]*$|\Z)")
CODE_SPANS = re.compile(r"(?s)(?<!\x60)(\x60+)(?!\x60).*?(?<!\x60)\1(?!\x60)")
LINK_TARGETS = re.compile(r"(?<=\])\((?:[^()\n]|\([^()\n]*\))*\)")
IDENTIFIERS = re.compile(
    r"\b(?:D-\d+|v\d+(?:\.\d+)+|(?:Study|Phase|section)\s+\d+|A\d+[a-z]?|"
    r"T\d+|[1-9]\d*[AB]|1/N)\b",
    re.IGNORECASE,
)
DATES = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|(?:19|20)\d{2}[-–](?:19|20)\d{2})\b"
    r"|(?<=the )(?:19|20)\d{2}(?= case\b)|(?<=by )(?:19|20)\d{2}(?=:)"
)
STRUCTURAL_INTEGERS = (
    r"^ {0,3}#{1,6} +\d+\.(?=\s)",  # Numbered section headings.
    r"^\|\s*[1-6](?=\s+(?:Problem|Model|Data|Challenges|Pipeline|Robustness)\s*\|)",
    # The six course recipe row labels above identify steps.
    r"\bhard stop [34]\b",  # Rule IDs for the two triggered hard stops.
)
INTEGER = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
NUMBER = rf"[+−-]?(?:{INTEGER}(?:\.\d+)?|\.\d+)(?:[eE][+−-]?\d+)?%?"
QUANTITY = re.compile(
    rf"(?<![\w.])(?:float\d+|{NUMBER})"
    r"|\b(?:ten(?= CEQ placebo-percentile entries| seeds)|three(?= ETFs| disclosed failures)"
    r"|one(?=-hour rule| pre-freeze test)|five(?= to ten seeds))\b"
)
NUMBER_WORDS = {1: "one", 3: "three", 5: "five", 10: "ten"}


def _prose_quantities(markdown: str) -> Counter[tuple[int, str]]:
    # Preserve line numbers when removing a multiline Markdown construct.
    for pattern in (FENCES, CODE_SPANS, LINK_TARGETS, IDENTIFIERS, DATES):
        markdown = pattern.sub(lambda match: "\n" * match[0].count("\n") or " ", markdown)
    quantities = Counter()
    for line_number, line in enumerate(markdown.splitlines(), start=1):
        for pattern in STRUCTURAL_INTEGERS:
            line = re.sub(pattern, " ", line)
        quantities.update((line_number, match[0]) for match in QUANTITY.finditer(line))
    return quantities


@cache
def _read_artifact(source: str) -> Any:
    path = ROOT / source
    if path.suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))
    if path.suffix == ".json":
        # Decimal preserves the printed exponent in values such as 1.5e-4.
        return json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    assert path.suffix == ".md", f"Unsupported artifact type: {source}"
    return path.read_text(encoding="utf-8")


def _csv_value(rows: list[dict[str, str]], selector: dict[str, Any]) -> Decimal:
    matching = [
        Decimal(row[selector["column"]])
        for row in rows
        if all(
            row[field] in expected if isinstance(expected, list) else row[field] == expected
            for field, expected in selector["row"].items()
        )
    ]
    assert matching, f"No CSV row matches {selector['row']!r}"
    match selector.get("aggregate"):
        case "min":
            return min(matching)
        case "max":
            return max(matching)
        case "unique":
            (value,) = set(matching)
            return value
        case None:
            (value,) = matching
            return value
        case operation:
            pytest.fail(f"Unsupported CSV aggregation: {operation}")


def _resolve(claim: dict[str, Any]) -> str:
    source = claim["source"]
    selector = claim["selector"]
    value = _read_artifact(source)
    if source.endswith(".csv"):
        value = _csv_value(value, selector)
    else:
        for key in selector.get("path", []):
            value = value[key]
        if "regex" in selector:
            matches = re.findall(selector["regex"], value, re.MULTILINE)
            assert len(matches) == 1, f"Expected one regex capture, found {matches!r}"
            (value,) = matches
            if claim["format"] != "s":
                value = Decimal(value) if "." in value else int(value)
        elif selector.get("count"):
            value = len(value)
        elif "count_nested" in selector:
            value = sum(len(item[selector["count_nested"]]) for item in value)
        elif "count_distinct" in selector:
            value = len({item[selector["count_distinct"]] for item in value})
        elif "count_matching" in selector:
            value = sum(re.search(selector["count_matching"], item) is not None for item in value)
        elif "difference" in selector:
            total, failed = selector["difference"]
            value = value[total] - value[failed]
        elif "max_of" in selector:
            value = max(value[key] for key in selector["max_of"])
    if "round_digits" in selector:
        value = round(value, selector["round_digits"])
    if "divide_by" in selector:
        value = Decimal(value) / selector["divide_by"]
    if selector.get("word"):
        value = NUMBER_WORDS[value]
    return format(value * claim["scale"], claim["format"])


def test_final_claim_values() -> None:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"), parse_float=Decimal)
    for claim in registry["claims"]:
        label = f"FINAL.md:{claim['line']} {claim['text']!r} from {claim['source']}"
        try:
            resolved = _resolve(claim)
        except (AssertionError, LookupError, OSError, TypeError, ValueError) as error:
            pytest.fail(f"{label}, selector {claim['selector']!r}: {error}")
        assert resolved == claim["text"], f"{label}: artifact formats as {resolved!r}"


def test_final_claim_coverage() -> None:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    occurrences = _prose_quantities(FINAL.read_text(encoding="utf-8"))
    indexed = Counter((item["line"], item["text"]) for item in registry["claims"])
    unresolved = Counter((item["line"], item["text"]) for item in registry["unresolved"])
    missing = occurrences - (indexed + unresolved)
    unused = (indexed + unresolved) - occurrences
    assert not (missing or unused), (
        f"FINAL.md uncovered occurrences (line, text): {dict(missing)}\n"
        f"Unused or duplicate registry entries (line, text): {dict(unused)}"
    )


def test_final_claims_all_resolved() -> None:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    details = "\n".join(
        f"FINAL.md:{item['line']} {item['text']!r}: {item['evidence']}"
        for item in registry["unresolved"]
    )
    assert not details, f"Unresolved FINAL.md claims:\n{details}"
