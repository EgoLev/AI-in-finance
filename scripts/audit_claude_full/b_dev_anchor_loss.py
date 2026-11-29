"""Dev-only (<=2012-12-31): equal-weight anchor validation loss vs the recorded calibration grid."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from aatc.config import load_protocol
from aatc.study2.accounting import engine
from aatc.study2.inputs import draft, load_primary, prepare

ROOT = Path(__file__).resolve().parents[2]
spec = draft(ROOT)
cfg = load_protocol()
end, cut = pd.Timestamp("2010-12-31"), pd.Timestamp("2012-12-31")
prep = prepare(load_primary(ROOT, cut), cfg, spec, "A1a", until=cut, fit_end=end)
s = prep.schedule
val = (s["decision"] > end).to_numpy()
tr = (s["exit"] <= end).to_numpy()
loss, sim = engine(4, 3)
out = {}
for tag, m in (("train", tr), ("val", val)):
    x, q, r = (t[m] for t in prep.batch)
    a = torch.full((len(q), 3), 1 / 3, dtype=torch.float64)
    out[tag] = dict(rows=int(m.sum()), anchor_loss=float(loss(a, q, r, cfg, 0.5, training=False)))
    # corner allocations for reference
    for k, nm in enumerate("ABC"):
        e = torch.zeros(len(q), 3, dtype=torch.float64)
        e[:, k] = 1
        out[tag][f"all_{nm}"] = float(loss(e, q, r, cfg, 0.5, training=False))
ev = json.loads((ROOT / "docs/study2/evidence/A1a-calibration.json").read_text())
cands = ev["DONE.json"]["candidates"]
best = {}
for c in cands:
    best.setdefault(c["model"], []).append(c["mean_val_loss"])
out["grid_summary"] = {
    k: dict(best=min(v), worst=max(v), median=float(np.median(v))) for k, v in best.items()
}
sel = ev["DONE.json"]["selected"]
out["selected_seed_losses"] = {k: v["seed_val_losses"] for k, v in sel.items()}
print(json.dumps(out, indent=1))
(ROOT / "scripts/audit_claude_full/out_b_dev_anchor_loss.json").write_text(
    json.dumps(out, indent=1)
)
