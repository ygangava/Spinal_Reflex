"""Experiment: does a slow leak on the SNN's torque accumulators remove the residual offset after a push?

  python -m scripts.report_acc_leak        → results/report/data/acc_leak.csv
  python -m scripts.report_acc_leak arm    → acc_leak_arm.csv: arm-trained SNN, pushes on every body, τ ∈ {∞, 256 ms}

Finding that motivates it (scripts.report_eval): after many pushes the arm ends up displaced (final error ≈ peak).
The 7 accumulators never leak, and once the arm is still the send-on-delta encoder sends no events, so the held
torque is never corrected → the SNN torque and the OSC pull-back balance at a wrong pose.

Fix tested here (no retraining): every tick, acc -= acc >> s  (a shift + subtract per joint, like the neuron leak).
Time constant ≈ 2^s ms. s = None is the trained SNN as-is. Bit-exact integer model (SNNFixedReflex) on the test pushes.
Hardware cost: 7 shifts + 7 subtracts per tick (one extra pass of 7 clocks, or free inside DONE).
"""
import csv
from pathlib import Path

import numpy as np

from scripts.mlp import parallel, heldout_cases

OUT = Path("results/report/data")
SHIFTS = [None, 10, 8, 7, 6, 5]          # τ ≈ 1024, 256, 128, 64, 32 ms


MODEL = "models/snn.npz"


def make(s, model=None):
    from reflex_snn.snn import SNNModel
    from reflex_snn.snn_fixed import SNNFixedModel, SNNFixedReflex

    class LeakyAccReflex(SNNFixedReflex):
        def compute(self, obs, priv=None):
            if s is not None:
                self.acc = self.acc - (self.acc >> s)          # floor shift, like a cheap hardware leak
            return super().compute(obs, priv)

    return LeakyAccReflex(SNNFixedModel(SNNModel.load(model or MODEL)))


def run_one(job):
    from osc import run_episode, DT
    seed, kind, p, s, model = job
    r = make(s, model)
    log = run_episode(p, t_end=(p.end_tick + round(1.0 / DT)) * DT, reflex=r, reflex_delay=1)
    e = 1000 * np.linalg.norm(log["e_p"], axis=1)
    on = p.onset_tick
    import mujoco
    import osc
    d2, bid = mujoco.MjData(osc.m), osc.m.body(p.body).id
    pos = np.empty((len(e), 3))
    for t in range(len(e)):
        d2.qpos[:7] = log["q"][t]
        mujoco.mj_kinematics(osc.m, d2)
        pos[t] = d2.xipos[bid]
    contact = 1000 * np.linalg.norm(pos - pos[0], axis=1)
    row = dict(seed=seed, kind=kind, push_id=p.push_id, body=p.body, contact_peak_mm=float(contact[on:].max()),
               contact_final_mm=float(contact[-1]), shift="none" if s is None else s,
               tau_ms="inf" if s is None else 2**s, peak_mm=float(e[on:].max()),
               auc_mm_s=float(e[on:].sum() * DT), final_mm=float(e[-1]),
               push_ops=float(np.mean(r.ops_lazy[on:p.end_tick])),
               total_ops=float(np.sum(r.ops_lazy)), ticks=len(r.ops_lazy))
    if kind == "press":
        hold_end = p.end_tick - p.rise_ticks
        row["hold_mm"] = float(e[hold_end - (p.dur_ticks - 2 * p.rise_ticks) // 4:hold_end].mean())
    return row


if __name__ == "__main__":
    import sys
    from dataclasses import replace
    from osc import DT
    arm = len(sys.argv) > 1 and sys.argv[1] == "arm"
    cases = [c for c in heldout_cases([200, 201], DT) if c[1] != "quiet"]
    if arm:
        from scripts.report_eval import BODIES
        cases = [(sd, k, replace(p, body=b)) for b in BODIES for sd, k, p in cases]
        SHIFTS = [None, 8]
    model = "models/snn_arm.npz" if arm else MODEL
    jobs = [(sd, k, p, s, model) for sd, k, p in cases for s in SHIFTS]
    print(f"{len(jobs)} episodes")
    rows = parallel(run_one, jobs, 8)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / ("acc_leak_arm.csv" if arm else "acc_leak.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    for kind in ("sustained", "impact", "press"):
        for s in SHIFTS:
            rr = [r for r in rows if r["kind"] == kind and r["shift"] == ("none" if s is None else s)]
            m = lambda k: np.mean([r[k] for r in rr])
            print(f"{kind:9} shift {str(s):5} peak {m('peak_mm'):6.2f} auc {m('auc_mm_s'):7.3f} final {m('final_mm'):6.2f}")
