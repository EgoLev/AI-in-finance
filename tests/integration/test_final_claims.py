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
DOCUMENTS = ("docs/FINAL.md", "docs/FINAL_v2.0.md")
REGISTRY = ROOT / "docs/final_claims.json"

FENCES = re.compile(r"(?ms)^ {0,3}(\x60{3,}|~{3,})[^\n]*\n.*?(?:^ {0,3}\1[\x60~]*[ \t]*$|\Z)")
CODE_SPANS = re.compile(r"(?s)(?<!\x60)(\x60+)(?!\x60).*?(?<!\x60)\1(?!\x60)")
LINK_TARGETS = re.compile(r"(?<=\])\((?:[^()\n]|\([^()\n]*\))*\)")
# Bibliographic details are citations, so retain only surrounding prose for claim checks.
REFERENCES = re.compile(r"(?ms)^ {0,3}##[ \t]+References[ \t]*$\n.*?(?=^ {0,3}#{1,2}[ \t]+|\Z)")
CITATIONS = re.compile(
    r"\([A-Z][A-Za-z'’-]+(?:(?:, | & )[A-Z][A-Za-z'’-]+| et al\.)*(?:, (?:19|20)\d{2})+\)"
)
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


def _ordered_quantities(markdown: str) -> dict[int, list[str]]:
    """Prose quantities by line number, in the order they appear on each line."""
    # Preserve line numbers when removing a multiline Markdown construct.
    for pattern in (FENCES, CODE_SPANS, LINK_TARGETS, REFERENCES, CITATIONS, IDENTIFIERS, DATES):
        markdown = pattern.sub(lambda match: "\n" * match[0].count("\n") or " ", markdown)
    ordered: dict[int, list[str]] = {}
    for line_number, line in enumerate(markdown.splitlines(), start=1):
        for pattern in STRUCTURAL_INTEGERS:
            line = re.sub(pattern, " ", line)
        tokens = [match[0] for match in QUANTITY.finditer(line)]
        if tokens:
            ordered[line_number] = tokens
    return ordered


def _prose_quantities(markdown: str) -> Counter[tuple[int, str]]:
    return Counter(
        (line, token) for line, tokens in _ordered_quantities(markdown).items() for token in tokens
    )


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
        label = f"{claim['document']}:{claim['line']} {claim['text']!r} from {claim['source']}"
        try:
            resolved = _resolve(claim)
        except (AssertionError, LookupError, OSError, TypeError, ValueError) as error:
            pytest.fail(f"{label}, selector {claim['selector']!r}: {error}")
        assert resolved == claim["text"], f"{label}: artifact formats as {resolved!r}"


def test_bibliography_does_not_hide_prose_quantities() -> None:
    markdown = (
        "A +2.60 pp contrast (Welch & Goyal, 2008) and 3 estimates (Bailey et al., 2014, 2017).\n"
        "## References\n"
        "A paper from 2008, volume 21.\n"
        "### Course notes\n"
        "Page 14.\n"
        "## Appendix\n"
        "A 95% interval.\n"
    )
    assert _ordered_quantities(markdown) == {1: ["+2.60", "3"], 7: ["95%"]}


def test_final_claim_coverage() -> None:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    occurrences = Counter(
        {
            (document, line, token): count
            for document in DOCUMENTS
            for (line, token), count in _prose_quantities(
                (ROOT / document).read_text(encoding="utf-8")
            ).items()
        }
    )
    indexed = Counter((item["document"], item["line"], item["text"]) for item in registry["claims"])
    unresolved = Counter(
        (item["document"], item["line"], item["text"]) for item in registry["unresolved"]
    )
    missing = occurrences - (indexed + unresolved)
    unused = (indexed + unresolved) - occurrences
    assert not (missing or unused), (
        f"Uncovered occurrences (document, line, text): {dict(missing)}\n"
        f"Unused or duplicate registry entries (line, text): {dict(unused)}"
    )


def test_final_claim_tokens_follow_document_order() -> None:
    """Registry entries on one line must list its quantities in the order the prose has them."""
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    registered: dict[tuple[str, int], list[str]] = {}
    for item in [*registry["claims"], *registry["unresolved"]]:
        registered.setdefault((item["document"], item["line"]), []).append(item["text"])
    for document in DOCUMENTS:
        ordered = _ordered_quantities((ROOT / document).read_text(encoding="utf-8"))
        for line, tokens in ordered.items():
            assert registered.get((document, line)) == tokens, (
                f"{document}:{line} registry order {registered.get((document, line))!r} "
                f"differs from prose order {tokens!r}"
            )


def test_final_claims_all_resolved() -> None:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    details = "\n".join(
        f"{item['document']}:{item['line']} {item['text']!r}: {item['evidence']}"
        for item in registry["unresolved"]
    )
    assert not details, f"Unresolved FINAL.md claims:\n{details}"


def test_current_study5_claims_include_registered_and_exploratory_evidence() -> None:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    claims = [item for item in registry["claims"] if item["document"] == "docs/FINAL.md"]
    sources = {item["source"] for item in claims}
    assert any(source.startswith("results/study5/final/") for source in sources)
    assert any(source.startswith("results/study5/posthoc/") for source in sources)
    other_study_sources = {"results/final/primary.json", "results/study2/evaluation/primary.json"}
    assert all(
        source.startswith("results/study5/") or source in other_study_sources for source in sources
    )
    # Keep interval endpoints and the reported contrast together, beyond token coverage.
    h1 = [item for item in claims if item["source"] == "results/study5/final/h1.json"]
    selectors = {tuple(item["selector"].get("path", [])) for item in h1}
    assert {("delta_ceq",), ("ci_low",), ("ci_high",)} <= selectors
