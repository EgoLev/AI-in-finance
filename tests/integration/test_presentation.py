"""Presentation kit dimensions, complete files, artifact provenance and scope."""

import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

pytestmark = pytest.mark.integration
DEST = Path("docs/presentation")


def test_nine_widescreen_figures_and_inventory():
    inventory = json.loads((DEST / "artifacts.json").read_text("utf-8"))["sha256"]
    assert set(inventory) == {p.name for p in DEST.iterdir() if p.name != "artifacts.json"}
    assert len(list(DEST.glob("*.png"))) == 9
    for path in DEST.glob("*.png"):
        assert path.with_suffix(".svg").is_file()
        with Image.open(path) as im:
            assert im.size == (4800, 2700)
            assert im.info["dpi"][0] == pytest.approx(300, abs=0.01)
        assert "Post-hoc exploratory (not pre-registered)" in path.with_suffix(".svg").read_text(
            "utf-8"
        )
    for name, digest in inventory.items():
        assert hashlib.sha256((DEST / name).read_bytes()).hexdigest() == digest
        if name.endswith((".svg", ".md", ".json")):
            assert b"\r" not in (DEST / name).read_bytes()
    assert not list(DEST.glob("*.ppt*")) and not list(DEST.glob("*.odp"))


def test_outline_and_examiner_preparation_are_evidence_based():
    outline = (DEST / "slides_outline.md").read_text("utf-8")
    slides = re.split(r"(?m)^## Slide \d+: ", outline)[1:]
    assert 10 <= len(slides) <= 12
    for slide in slides:
        assert 2 <= len(re.findall(r"(?m)^- ", slide)) <= 4
        assert "Source artifact:" in slide and "Speaker notes:" in slide
        figure = re.search(r"Figure: `([^`]+)`", slide)[1]
        assert (DEST / figure).is_file()
    qa = (DEST / "qa_prep.md").read_text("utf-8")
    assert 15 <= len(re.findall(r"(?m)^## \d+\.", qa)) <= 20
    for phrase in (
        "buy SPY",
        "static mix weak",
        "placebo comparable",
        "Why weekly",
        "look-ahead",
        "Transformer for three",
        "change the conclusion",
        "LLMs",
    ):
        assert phrase in qa
    bench = pd.read_csv("results/final/posthoc/benchmarks.csv").set_index("policy")
    assert f"SPY Sharpe {bench.loc['spy', 'sharpe']:.4f}" in qa
