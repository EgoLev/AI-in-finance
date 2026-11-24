"""Isolated CUDA software/determinism probe on synthetic data, never a real forecaster run."""

import hashlib
import json
import platform
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from aatc.study2.forecaster import ForecastSpec, Pool, fit_volatility
from aatc.study2.seal import digest


def main() -> None:
    hardware = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,power.limit",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    dates = pd.bdate_range("2000-01-01", periods=125)
    series = {"synthetic": pd.Series(np.sin(np.arange(125)) / 100, index=dates)}
    spec = ForecastSpec()
    pool = Pool(series, dates[-1], spec)
    report = dict(
        timestamp_utc=datetime.now(UTC).isoformat(),
        host=platform.node(),
        gpu_query=hardware,
        torch_version=torch.__version__,
        CUDA=torch.version.cuda,
        default_environment_sha256={
            name: digest(Path(name)) for name in ("pyproject.toml", "uv.lock")
        },
        spec=asdict(spec),
        device="cuda",
        synthetic_only=True,
        reproducibility_scope="same GPU type/software only; not cross-GPU bit equivalence",
    )
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA build/device unavailable")
        first, _ = fit_volatility(pool, epochs=1, device="cuda")
        second, _ = fit_volatility(pool, epochs=1, device="cuda")
        hashes = []
        for model in (first, second):
            raw = b"".join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())
            hashes.append(hashlib.sha256(raw).hexdigest())
        if hashes[0] != hashes[1]:
            raise RuntimeError("two same-GPU fits differ")
        report.update(
            identical=True, state_sha256=hashes, peak_vram_bytes=torch.cuda.max_memory_allocated()
        )
    except (RuntimeError, OSError) as error:
        report.update(device="cpu", identical=False, CPU_float32_fallback_reason=str(error))
    Path("docs/study2/hardware.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
