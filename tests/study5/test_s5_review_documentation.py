"""Keep the D-120 correction qualified without editing locked protocol files."""

from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ["docs/study5/D-118-correction.md", "docs/course/DECISIONS.md"])
def test_d120_distinguishes_hypothesis_objective_and_oracle(name):
    text = Path(name).read_text(encoding="utf-8")
    if name.endswith("DECISIONS.md"):
        text = text.split("**D-120", 1)[1]
    assert "possible explanation" in text
    assert "negative Sharpe" in text
    assert "surrogate oracle" in text
    assert "established cause" in text
