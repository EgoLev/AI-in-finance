"""D-066 explicit execution scope; retired steps cannot be revived by an old launcher name."""

from pathlib import Path

from aatc.study2.inputs import draft

HUMAN_STEPS = frozenset(("A1a", "K", "forecaster-evaluation"))
ALLOWED_STEPS = HUMAN_STEPS | frozenset(
    (
        "controls-A1a-D066",
        "A1a-calibration",
        "controls-A1a-selected",
        "scratch-A1a",
    )
)


def check(root: Path, step: str, *, synthetic: bool, human_launch: bool) -> None:
    """Never start a withdrawn step or real walk from an unattested preparation command."""
    if synthetic:
        return
    if draft(root)["execution"].get("variants") == ["A1a"]:
        if step not in ALLOWED_STEPS:
            raise PermissionError("D-066: retired/withdrawn steps may not execute")
        if step in HUMAN_STEPS and not human_launch:
            raise PermissionError(
                "real runs require explicit --human-launch; agent must not launch"
            )
