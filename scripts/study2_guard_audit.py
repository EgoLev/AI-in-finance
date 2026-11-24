"""Scan Study 2 production source for forbidden Study 1 fitted-state dependencies."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ALLOWED_AATC = {
    "aatc.config",
    "aatc.data.snapshot",
    "aatc.data.returns",
    "aatc.data.view",
    "aatc.data.calendar",
    "aatc.data.verify",
    "aatc.schedule",
    "aatc.features.daily",
    "aatc.features.normalizer",
    "aatc.features.sequences",
    "aatc.strategies.sleeves",
    "aatc.portfolio.simulator",
    "aatc.models.allocation",
    "aatc.models.residual",
    "aatc.training.loss",
    "aatc.training.trainer",
    "aatc.execution",
    "aatc.evaluation.metrics",
    "aatc.evaluation.inference",
}


def violations(
    source: str, *, allow_sealed_decoder: bool = False, allow_artifact_decoder: bool = False
) -> list[str]:
    tree = ast.parse(source)
    failures = []
    compact = source.replace("\\", "/").replace(" ", "").lower()
    # Joining separate Path segments, concatenated literals and direct paths are all covered.
    literals = (
        " ".join(
            str(n.value)
            for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
        )
        .replace("\\", "/")
        .lower()
    )
    for folder in ("runs", "final"):
        if re.search(rf"results[/\"'+()]*{folder}", compact) or f"results/{folder}" in literals:
            failures.append("forbidden Study 1 result path")
    strings = {
        n.value.lower().strip("/\\")
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }
    if "results" in strings and ({"runs", "final"} & strings):
        failures.append("joined forbidden result path")
    for node in ast.walk(tree):
        modules = []
        if isinstance(node, ast.Import):
            modules = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
            if any(a.name in {"load", "read_parquet"} for a in node.names):
                failures.append("unreviewed imported state/data decoder")
        for module in modules:
            if module == "aatc" or (
                module.startswith("aatc.")
                and not (module in ALLOWED_AATC or module.startswith("aatc.study2."))
            ):
                failures.append("unreviewed Study 1 import: " + module)
            if module in {"importlib", "pickle", "joblib", "runpy"}:
                failures.append("dynamic import/state deserialization is not allowed")
        if isinstance(node, ast.Call):
            name = (
                node.func.attr
                if isinstance(node.func, ast.Attribute)
                else node.func.id
                if isinstance(node.func, ast.Name)
                else ""
            )
            if name == "read_parquet" and not allow_sealed_decoder:
                failures.append("parquet decoding must pass the dedicated seal boundary")
            if isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec", "__import__"}:
                failures.append("dynamic source execution")
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in {"load", "loads"}
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id not in {"json", "yaml"}
                and not (
                    allow_artifact_decoder
                    and node.func.value.id == "np"
                    and node.func.attr == "load"
                )
            ):
                failures.append("unreviewed state deserializer")
    return failures


def main() -> None:
    failures = {
        str(p): violations(
            p.read_text("utf-8"),
            allow_sealed_decoder=p.name in {"seal.py", "inputs.py"},
            allow_artifact_decoder=p.name == "artifacts.py",
        )
        for p in Path("src/aatc/study2").rglob("*.py")
    }
    bad = {name: reasons for name, reasons in failures.items() if reasons}
    if bad:
        raise ValueError(bad)
    print("Study 2 production source has no prohibited fitted-state paths/imports.")


if __name__ == "__main__":
    main()
