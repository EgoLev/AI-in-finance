"""Real-data (dev-years only) future-poisoning probe of Study-2 fold fitting. No 2013+ data is
loaded: fold years 2011 and 2012 use frames truncated at <= 2012-01-10 / 2013-01-10 by the code
itself... NOTE fit_fold for year 2012 reads up to 2013-01-10, so only year 2011 (until 2012-01-10)
is used here. In-memory; nothing is written. K is exercised with a *proxy* equity frame built from
IEF dev data (EWJ stays sealed)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from aatc.study2 import walk
from aatc.study2.inputs import draft, load_primary

ROOT = Path(__file__).resolve().parents[2]
spec = draft(ROOT)
END = pd.Timestamp("2010-12-31")
out = {}


def cut_loader(root, until):
    assert until <= pd.Timestamp("2012-01-10"), "refuse to load anything past dev+10 days"
    return load_primary(root, until)


frames_clean = {}


def make_loader(poison: bool, seed: int):
    def loader(root, until):
        frames = cut_loader(root, until)
        if poison:
            rng = np.random.default_rng(seed)
            for _name, f in frames.items():
                mask = f.index > END
                for col in f.select_dtypes("float").columns:
                    f.loc[mask, col] = f.loc[mask, col].to_numpy() * rng.uniform(
                        0.5, 1.8, int(mask.sum())
                    )
        return frames

    return loader


def confirmation(poison: bool, seed: int):
    base = make_loader(poison, seed)

    def loader(root, until):
        frames = base(root, until)
        proxy = load_primary(root, until)["IEF"].copy()  # dev-only proxy for a sealed equity ETF
        if poison:
            rng = np.random.default_rng(seed + 1)
            mask = proxy.index > END
            for col in proxy.select_dtypes("float").columns:
                proxy.loc[mask, col] = proxy.loc[mask, col].to_numpy() * rng.uniform(
                    0.5, 1.8, int(mask.sum())
                )
        frames["EWJ"] = proxy
        return frames

    return loader


for variant in ("A1a", "K"):
    for name in spec["runtime"]["models"]:
        s = spec["calibration"]["selected_A1a"][name]
        unit = dict(
            year=2011,
            variant=variant,
            model=name,
            seed=0,
            epochs=min(s["epochs"], 100),
            lr=s["lr"],
            decay=s["decay"],
        )
        res = {}
        for tag, poison in (("clean", False), ("poison", True)):
            loader = make_loader(poison, 5) if variant == "A1a" else confirmation(poison, 5)
            walk.load_primary = loader
            walk.confirmation_frames = loader
            arrays, meta = walk.fit_fold(ROOT, unit)
            res[tag] = (arrays, meta)
        a, b = res["clean"][0], res["poison"][0]
        keys = [k for k in a if k.startswith("state::") or k.startswith("normalizer_")]
        same = {k: a[k].tobytes() == b[k].tobytes() for k in keys}
        out[f"{variant}-{name}"] = {
            "train_last_exit": res["clean"][1]["train_last_exit"],
            "train_rows": res["clean"][1]["train_rows"],
            "n_state_and_normalizer_arrays": len(keys),
            "all_bit_identical": all(same.values()),
            "test_allocations_differ_after_poison": a["allocations"].tobytes()
            != b["allocations"].tobytes(),
        }
        print(variant, name, out[f"{variant}-{name}"], flush=True)
(ROOT / "scripts/audit_claude_full/out_b_poison_real_dev.json").write_text(
    json.dumps(out, indent=1)
)
