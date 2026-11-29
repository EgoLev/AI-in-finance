"""Small offline CPU probes and compute estimates for the course runner."""

from __future__ import annotations

import json
import platform
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import pandas as pd
import psutil
import torch
from course_monitor import Execution, fit_monitored

from aatc.config import Protocol, load_protocol
from aatc.models.residual import feature_dimension

ARCHIVE = Path("course/regularisation/results")
SMOKE_ROWS = 80
SMOKE_EPOCHS = 3


def design_fingerprint(config: Protocol) -> dict[str, str]:
    return {
        "protocol_sha256": sha256(Path("configs/protocol.yaml").read_bytes()).hexdigest(),
        "snapshot_manifest_sha256": sha256(
            (Path(config.data.snapshot_dir) / "manifest.json").read_bytes()
        ).hexdigest(),
        "torch": str(torch.__version__),
        "cpu": platform.machine(),
        "runner": "sequential-v1",
    }


def cpu_probe(config: Protocol, execution: Execution) -> dict[str, float]:
    """Measure bounded synthetic CPU work without reading training or test outcomes."""
    from course_regularisation import candidates, variant_config

    profile = {}
    generator = torch.Generator().manual_seed(10)
    x = torch.randn(
        SMOKE_ROWS + 16,
        config.features.lookback_days,
        feature_dimension(config),
        generator=generator,
        dtype=torch.float64,
    )
    q = torch.eye(4, dtype=torch.float64)[:3].expand(len(x), -1, -1)
    r = 0.01 * torch.randn(len(x), 4, generator=generator, dtype=torch.float64)
    # Warm up PyTorch and its optimizer before measuring the small sequence fits.
    _ = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))])
    for variant in candidates(config):
        if variant.name in ("smaller_no_decay", "smaller_no_dropout"):
            continue
        started = perf_counter()
        fit_monitored(
            variant.model,
            torch.zeros(3, dtype=torch.float64),
            (x[:SMOKE_ROWS], q[:SMOKE_ROWS], r[:SMOKE_ROWS]),
            (x[SMOKE_ROWS:], q[SMOKE_ROWS:], r[SMOKE_ROWS:]),
            variant_config(config, variant),
            lambda_=0.5,
            epochs=SMOKE_EPOCHS,
            seed=0,
            lr=variant.lr,
            weight_decay=variant.decay,
            execution=execution,
        )
        profile[variant.name] = (perf_counter() - started) / SMOKE_EPOCHS
    return profile


def preflight(root: Path, execution: Execution, max_epochs: int, *, estimate: bool) -> None:
    """Report observed smoke throughput and an approximate sequential training budget."""
    from course_regularisation import write_json

    config = load_protocol()
    memory = psutil.virtual_memory()
    print(
        f"CPU float64, {execution.threads} threads, one fit, "
        f"{execution.chunk_size} feature windows per chunk. "
        f"RAM {memory.total / 2**30:.1f} GiB total."
    )
    mps = torch.backends.mps
    print(f"Metal build={mps.is_built()}, device visible={mps.is_available()}.")
    if mps.is_available():
        try:
            torch.zeros(1, device="mps", dtype=torch.float64)
        except (RuntimeError, TypeError):
            print("Metal cannot run the study's float64 training.")
    settings = {"design": design_fingerprint(config), **asdict(execution), "rows": SMOKE_ROWS}
    key = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    path = Path("results/cache/course_regularisation") / f"smoke_{key}.json"
    if path.exists():
        profile = json.loads(path.read_text())
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        profile = cpu_probe(config, execution)
        write_json(path, profile)
    for name, seconds in profile.items():
        print(f"Synthetic {name}: {seconds:.3f} s/epoch ({SMOKE_ROWS} train + 16 validation).")
    if not estimate:
        return
    archived = json.loads((ARCHIVE / "selection.json").read_text())["dev_split"]
    train = len(archived["train_decisions"])
    validation = len(archived["validation_decisions"])
    seed_count = len(config.calibration.calib_seeds)
    dev = sum(profile.values()) + 2 * profile["smaller"]
    dev *= (train + validation) / (SMOKE_ROWS + 16) * seed_count * max_epochs
    print(
        f"Fresh development at the {max_epochs}-epoch cap: approximately {dev / 60:.1f} min "
        "before patience and completed-fit reuse."
    )
    selection = root / "selection.json"
    if selection.exists():
        frozen = json.loads(selection.read_text())["frozen"]
        rows = pd.read_csv(ARCHIVE / "walkforward_splits.csv")["training_weeks"]
        annual = (
            sum(
                profile[item["variant"]["name"]] * sum(item["epochs"].values())
                for item in frozen.values()
            )
            * rows.sum()
            / SMOKE_ROWS
        )
        print(f"Fresh frozen annual fits: approximately {annual / 60:.1f} min, before cache reuse.")
    # One float64 attention-score matrix per active chunk, useful for comparing chunk sizes.
    attention = (
        execution.chunk_size
        * config.models.transformer.n_heads
        * config.features.lookback_days**2
        * 8
        / 2**20
    )
    print(
        f"Transformer attention scores: about {attention:.1f} MiB per matrix at this chunk size. "
        "Other tensors and the Python process add memory."
    )
    print("Timing extrapolates from a tiny CPU run. Data prep and scoring add overhead.")
