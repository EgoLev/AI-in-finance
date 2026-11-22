"""Human-supplied attribution remains explicit and is not presented as completed verification."""

from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


def test_disclosure_covers_human_requested_contributions():
    disclosure = Path("docs/LLM_USE.md").read_text("utf-8")
    for phrase in (
        "Opus 5.5",
        "claude.ai",
        "v2/v3",
        "PROTOCOL defaults",
        "TEST_PLAN",
        "T06",
        "v0.10",
        "v0.11",
        "COURSE_CONCEPTS.md",
        "D-034/D-035",
        "D-040/D-041",
        "final report review",
        "relayed and approved",
        "## Team verification",
        "[FILL IN",
    ):
        assert phrase in disclosure
    assert disclosure == Path("results/final/posthoc/llm_use.md").read_text("utf-8")
    assert "docs/LLM_USE.md" in Path("llm_use.md").read_text("utf-8")
