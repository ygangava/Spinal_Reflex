"""Experiment: does a slow leak on the SNN's torque accumulators remove the residual offset after a push?

  python -m scripts.report_acc_leak        → results/report/data/acc_leak.csv
  python -m scripts.report_acc_leak arm    → acc_leak_arm.csv: arm-trained SNN, pushes on every body, τ ∈ {∞, 256 ms}
  python -m scripts.report_acc_leak val    → acc_leak_arm_val.csv: same, VALIDATION pushes (seed 100), full τ sweep.
                                             τ is chosen here, never on test (rule: weakest leak with mean final ≤ 1 mm).
  python -m scripts.report_acc_leak hold-val --workers 8
      → runs/acc_hold_arm_val.csv: constant leak vs spike-triggered output hold, same validation cases.
  python -m scripts.report_acc_leak hold-test --workers 8
      → results/report/data/acc_hold_arm_test.csv: constant leak vs the fixed 192 ms hold on seeds 200 and 201.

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
HOLD_BASELINE = (8, 0)                   # (decay shift, hold ticks)
HOLD_SELECTED = (7, 192)                 # selected on seed 100


MODEL = "models/snn.npz"


def make(s, model=None, *, hold_ticks=0):
    from reflex_snn.snn import SNNModel
    from reflex_snn.snn_fixed import SNNFixedModel, SNNFixedReflex

    # The leak now lives in the golden model (snn_fixed.acc_leak_fixed, acc_shift): same op, same place (tick start).
    return SNNFixedReflex(SNNFixedModel(SNNModel.load(model or MODEL), acc_shift=s or 0,
                                       acc_hold_ticks=hold_ticks))


def run_one(job):
    return evaluate_case(*job)


def evaluate_case(seed, kind, p, s, model, hold_ticks=0):
    from osc import run_episode, DT
    r = make(s, model, hold_ticks=hold_ticks)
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
    if not hold_ticks:
        from scripts.report_eval import rtl_cost
        _, clocks, rops, _, _ = rtl_cost(r)
        row.update(rtl_ops_mean=float(rops.mean()) + (7 if s is not None else 0),
                   rtl_clocks_mean=float(clocks.mean()))
    if kind == "press":
        hold_end = p.end_tick - p.rise_ticks
        row["hold_mm"] = float(e[hold_end - (p.dur_ticks - 2 * p.rise_ticks) // 4:hold_end].mean())
    return row


if __name__ == "__main__":
    import argparse
    from dataclasses import replace
    from osc import DT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="", choices=("", "arm", "val", "hold-val", "hold-test"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    mode = args.mode
    arm = mode in ("arm", "val", "hold-val", "hold-test")
    if mode in ("val", "hold-val"):                     # use only seed 100 for tuning
        from scripts.mlp import development_cases
        from disturbance import press_pushes
        cases = development_cases([100], DT) + [(100, "press", p) for p in press_pushes(100, DT)]
    else:
        cases = [c for c in heldout_cases([200, 201], DT) if c[1] != "quiet"]
    if arm:
        from scripts.report_eval import BODIES
        cases = [(sd, k, replace(p, body=b)) for b in BODIES for sd, k, p in cases]
        SHIFTS = [None, 8] if mode == "arm" else [None, 10, 9, 8, 7, 6, 5]
    model = "models/snn_arm.npz" if arm else MODEL
    if mode in ("hold-val", "hold-test"):
        configs = (HOLD_BASELINE, HOLD_SELECTED)
        if mode == "hold-val":
            configs += ((7, 256),)
            path = Path("runs/acc_hold_arm_val.csv")
        else:
            path = OUT / "acc_hold_arm_test.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for shift, hold_ticks in configs:
            print(f"{len(cases)} episodes: shift={shift}, hold={hold_ticks} ticks", flush=True)
            jobs = [(sd, k, p, shift, model, hold_ticks) for sd, k, p in cases]
            current = parallel(run_one, jobs, args.workers)
            for row in current:
                row["hold_ticks"] = hold_ticks
            rows.extend(current)
            final = np.mean([r["contact_final_mm"] for r in current])
            sustained = np.mean([r["contact_peak_mm"] for r in current if r["kind"] == "sustained"])
            print(f"  sustained peak={sustained:.3f} mm, all final={final:.3f} mm", flush=True)
        # The existing RTL models only constant leakage, so omit its estimates
        # from this comparison.
        keys = [k for k in dict.fromkeys(k for r in rows for k in r) if not k.startswith("rtl_")]
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {path}")
        raise SystemExit

    jobs = [(sd, k, p, s, model) for sd, k, p in cases for s in SHIFTS]
    print(f"{len(jobs)} episodes")
    rows = parallel(run_one, jobs, args.workers)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    name = {"arm": "acc_leak_arm.csv", "val": "acc_leak_arm_val.csv"}.get(mode, "acc_leak.csv")
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    for kind in ("sustained", "impact", "press"):
        for s in SHIFTS:
            rr = [r for r in rows if r["kind"] == kind and r["shift"] == ("none" if s is None else s)]
            m = lambda k: np.mean([r[k] for r in rr])
            print(f"{kind:9} shift {str(s):5} peak {m('peak_mm'):6.2f} auc {m('auc_mm_s'):7.3f} final {m('final_mm'):6.2f}")
