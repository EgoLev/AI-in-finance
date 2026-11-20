"""Archive unchanged pytest control artifacts for the authorized v0.10 amendment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from aatc.config import load_protocol, protocol_sha256
from aatc.models.allocation import residual_allocation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=("A", "B"), required=True)
    parser.add_argument("--pytest-exit-code", type=int, required=True)
    parser.add_argument("--wall-seconds", type=float, required=True)
    args = parser.parse_args()
    config = load_protocol()
    outputs = {
        path.parent.name: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(
            Path(".pytest_tmp").glob("tests_integration_test_controls*/control.json")
        )
    }
    if len(outputs) != 9:
        raise RuntimeError(f"expected all nine unchanged control artifacts, got {len(outputs)}")
    b = torch.tensor(
        [5.632637755573944, -4.531285786285186, -4.268694760883159], dtype=torch.float64
    )
    anchor = b.softmax(-1)
    zero = torch.zeros_like(b, requires_grad=True)

    def mapping(value: torch.Tensor) -> torch.Tensor:
        return residual_allocation(anchor, value, config.models.residual.epsilon)

    jacobian = torch.autograd.functional.jacobian(mapping, zero)
    old_jacobian = torch.autograd.functional.jacobian(lambda value: (b + value).softmax(-1), zero)
    source_paths = [
        "tests/integration/test_controls.py",
        "src/aatc/models/allocation.py",
        "src/aatc/models/residual.py",
        "src/aatc/training/trainer.py",
        "src/aatc/models/static.py",
        "src/aatc/training/loss.py",
        "src/aatc/portfolio/simulator.py",
    ]
    report = {
        "step": args.step,
        "protocol_sha256": protocol_sha256(),
        "residual": config.models.residual.model_dump(),
        "transformer": config.models.transformer.model_dump(),
        "control_pytest_exit_code": args.pytest_exit_code,
        "control_wall_seconds": args.wall_seconds,
        "control_artifacts": outputs,
        "synthetic_static_logits": b.tolist(),
        "synthetic_static_allocation": anchor.tolist(),
        "init_allocation_logit_jacobian": jacobian.tolist(),
        "init_allocation_logit_jacobian_norm": float(jacobian.norm()),
        "former_logit_residual_jacobian_norm": float(old_jacobian.norm()),
        "lambda_calibration": json.loads(
            Path("results/calibration/lambda.json").read_text(encoding="utf-8")
        ),
        "source_sha256": {
            path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in source_paths
        },
    }
    if args.step == "B":
        previous = json.loads(
            Path("scripts/diagnostics/t06_v010_step_a.json").read_text(encoding="utf-8")
        )
        report["control_execution_groups"] = [
            "overfit or positive_last_day",
            "positive_sequence",
            "negative_noise",
        ]
        report["non_transformer_artifacts_equal_step_a"] = {
            name: value == previous["control_artifacts"][name]
            for name, value in outputs.items()
            if "transformer" not in name and "positive_sequence" not in name
        }
    output = Path(f"scripts/diagnostics/t06_v010_step_{args.step.lower()}.json")
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Archived {len(outputs)} control artifacts to {output}")
    print(f"Initial sensitivity: {float(jacobian.norm()):.12g}")


if __name__ == "__main__":
    main()
