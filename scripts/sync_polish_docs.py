"""Publish current living documentation separately from the preserved v1.0 snapshots."""

from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    post = root / "results/final/posthoc"
    for source, name in (("docs/LLM_USE.md", "llm_use.md"), ("docs/DECISIONS.md", "decisions.md")):
        (post / name).write_text((root / source).read_text("utf-8"), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
