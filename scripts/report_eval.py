"""Report evaluation: every controller on the held-out TEST pushes (seeds 200, 201), clean sensors.

  python -m scripts.report_eval            → results/report/data/{episodes.csv, traces.npz, event_hist.csv}
  python -m scripts.report_eval dev        → results/report/data/episodes_dev.csv (validation seed 100, for comparison)
  python -m scripts.report_eval bodies     → episodes_bodies.csv: same test pushes applied to link3..link7 + hand
  python -m scripts.report_eval bodies-arm → episodes_bodies_arm.csv: same, with the arm-trained models (scripts.arm_train)
  python -m scripts.report_eval energy     → episodes_energy.csv: cheaper variants for the accuracy-vs-energy plot
                                             (periodic MLP hidden 1..16, delta MLP k 0.3..3), every body

Every episode also records where the push lands: contact-point displacement (the pushed body's COM, via forward
kinematics of the logged q) and joint-space error |q - q0|, since a link push can move the elbow a lot while the
hand (what OSC regulates) barely moves.

Controllers (all reflexes get +1 tick output delay, like scripts/mlp.py and scripts/observer.py):
  OSC, High-KP OSC, Oracle (true push torque, 2 ticks late), Momentum observer K=1000,
  periodic MLP, delta MLP (k = 0.1, same encoder threshold as the SNN), SNN (float), SNN fixed (bit-exact to the RTL).

Per episode: peak / AUC hand error from push onset, final error, press hold error, and compute:
  ops per tick (native units: MLP = MACs, SNN = adds, observer ~112 MACs) in the calm / push / after windows,
  SNN input events and spikes, and RTL clocks per tick for SNN fixed (198 + 66 × events, validated by tb_core).
"""
import csv
import json
from pathlib import Path

import numpy as np

from scripts.mlp import parallel, heldout_cases

OUT = Path("results/report/data")
SEEDS = [200, 201]
CONTROLLERS = ["OSC", "High-KP OSC", "Oracle", "Observer", "MLP", "Delta MLP", "SNN", "SNN fixed"]
OBSERVER_MACS = 112            # 2 matrix-vector products (docs/OBSERVER.md); M(q), b come from the OSC
RTL_CALM_CLOCKS, RTL_CLOCKS_PER_EVENT = 198, 66   # measured in tb_core (3 × 65 passes + 3, and 65 ADD + 1 WAIT)


def rtl_cost(r):
    """Per-tick RTL clocks and arithmetic of the core WITH the calm-tick skip, from the golden model's v trace.
    Exact model (validated against tb_core on every tick): with s = all v settled (leak(v) == v, v < 4096) at the
    start of the tick and n events: 3 clocks if s and n == 0; 133 + 66n if s (LEAK skipped); else 198 + 66n.
    Arithmetic: event adds + spike adds (ops_lazy) + 64 leak ops if LEAK runs + 64 compares if FIRE runs."""
    from reflex_snn.snn_fixed import leak_fixed
    ev = np.array([a.sum() + b.sum() for a, b in zip(r.trace["on"], r.trace["off"])])
    V = np.array(r.trace["v"], np.int64)
    prev = np.vstack([np.zeros((1, V.shape[1]), np.int64), V[:-1]])
    settled = np.all(leak_fixed(prev) == prev, axis=1) & np.all(prev < 4096, axis=1)
    clocks = np.where(settled & (ev == 0), 3, np.where(settled, 133, 198) + 66 * ev)
    lazy = np.asarray(r.ops_lazy, float)
    ops = lazy + 64 * (~settled) + 64 * ~(settled & (ev == 0))
    return ev, clocks, ops, lazy, settled
BODIES = ["link3", "link4", "link5", "link6", "link7", "hand"]
BODY_CONTROLLERS = ["OSC", "Oracle", "Observer", "MLP", "Delta MLP", "SNN fixed"]
MLP_SIZES = [1, 2, 4, 8, 16]
DELTA_KS = [0.3, 1.0, 1.5, 2.0, 3.0]
ENERGY_CONTROLLERS = [f"MLP arm h{h}" for h in MLP_SIZES] + [f"Delta MLP arm k{k:g}" for k in DELTA_KS]
ARM_CONTROLLERS = ["MLP arm", "Delta MLP arm", "SNN arm", "SNN fixed arm"]
MODEL_PATHS = {"hand": ("models/mlp_history.npz", "models/snn.npz"), "arm": ("models/mlp_arm.npz", "models/snn_arm.npz")}
TRACE_PICKS = {("sustained", 0), ("impact", 0), ("press", 0), ("sustained", 5), ("impact", 7)}   # (kind, push_id), seed 200


def make(name):
    from osc import DT, HIGH_KP_GAINS
    from reflexes.reflex import OracleReflex
    from reflexes.mlp_reflex import MLPModel, MLPReflex
    from reflexes.delta_mlp_reflex import DeltaMLPReflex
    from reflexes.observer_reflex import MomentumObserver
    from reflex_snn.snn import SNNModel, SNNReflex
    from reflex_snn.snn_fixed import SNNFixedModel, SNNFixedReflex
    if name.startswith("MLP arm h"):                     # smaller periodic MLPs (scripts.arm_train mlp-sizes)
        r = MLPReflex(MLPModel.load(f"models/mlp_arm_h{int(name.split('h')[-1])}.npz"), DT)
        return {"reflex": r, "reflex_delay": 1}, r
    if name.startswith("Delta MLP arm k"):               # delta MLP with a larger event threshold → fewer updates
        r = DeltaMLPReflex(MLPModel.load(MODEL_PATHS["arm"][0]), float(name.split(" k")[-1]))
        return {"reflex": r, "reflex_delay": 1}, r
    tag = "arm" if name.endswith(" arm") else "hand"
    mlp_path, snn_path = MODEL_PATHS[tag]
    name = name.removesuffix(" arm")
    if name == "OSC":
        return {}, None
    if name == "High-KP OSC":
        return {"gains": HIGH_KP_GAINS}, None
    if name == "Oracle":
        return {"reflex": OracleReflex(), "reflex_delay": 2}, None
    if name == "Observer":
        r = MomentumObserver(1000)
    elif name == "MLP":
        r = MLPReflex(MLPModel.load(mlp_path), DT)
    elif name == "Delta MLP":
        r = DeltaMLPReflex(MLPModel.load(mlp_path), 0.1)
    elif name == "SNN":
        r = SNNReflex(SNNModel.load(snn_path))
    else:
        r = SNNFixedReflex(SNNFixedModel(SNNModel.load(snn_path)))
    return {"reflex": r, "reflex_delay": 1}, r


def ops_per_tick(name, r, n):
    if name.startswith("MLP arm h"):
        return np.full(n, 35.0 * int(name.split("h")[-1]))     # (28 + 7) × hidden MACs every tick
    if name.startswith("Delta MLP arm k"):
        return np.asarray(r.ops, float)
    name = name.removesuffix(" arm")
    if name == "MLP":
        return np.full(n, 2240.0)
    if name == "Observer":
        return np.full(n, float(OBSERVER_MACS))
    if name == "Delta MLP":
        return np.asarray(r.ops, float)
    if name in ("SNN", "SNN fixed"):
        return np.asarray(r.ops_lazy, float)
    return np.zeros(n)


def run_one(job):
    from osc import run_episode, DT
    seed, kind, p, name = job
    kw, r = make(name)
    log = run_episode(p, t_end=(p.end_tick + round(1.0 / DT)) * DT, **kw)
    e = 1000 * np.linalg.norm(log["e_p"], axis=1)
    n = len(e)
    on, end, after = p.onset_tick, p.end_tick, min(n, p.end_tick + round(0.6 / DT))
    ops = ops_per_tick(name, r, n)
    ops = np.pad(ops, (n - len(ops), 0)) if len(ops) < n else ops[:n]     # delay can shift by a tick
    row = dict(seed=seed, kind=kind, push_id=p.push_id, controller=name,
               peak_mm=float(e[on:].max()), auc_mm_s=float(e[on:].sum() * DT), final_mm=float(e[-1]),
               calm_ops=float(ops[:on].mean()), push_ops=float(ops[on:end].mean()),
               after_ops=float(ops[end:after].mean()), total_ops=float(ops.sum()), ticks=n,
               push_ms=(end - on), peak_force_n=float(np.linalg.norm(log["f_push"], axis=1).max()))
    # where the push lands: contact point (pushed body's COM, where xfrc_applied acts) and joint space
    import mujoco
    import osc
    d2 = mujoco.MjData(osc.m)
    bid = osc.m.body(p.body).id
    pos = np.empty((n, 3))
    for t in range(n):
        d2.qpos[:7] = log["q"][t]
        mujoco.mj_kinematics(osc.m, d2)
        pos[t] = d2.xipos[bid]
    contact = 1000 * np.linalg.norm(pos - pos[0], axis=1)
    jerr = np.linalg.norm(log["q"] - log["q"][0], axis=1)
    row.update(body=p.body, contact_peak_mm=float(contact[on:].max()), contact_final_mm=float(contact[-1]),
               contact_auc_mm_s=float(contact[on:].sum() * DT),
               joint_peak_rad=float(jerr[on:].max()), joint_final_rad=float(jerr[-1]))
    if kind == "press":
        hold_end = p.end_tick - p.rise_ticks
        hold_start = hold_end - (p.dur_ticks - 2 * p.rise_ticks) // 4
        row["hold_mm"] = float(e[hold_start:hold_end].mean())
    trace, ev_counts = None, None
    if name.removesuffix(" arm") == "SNN fixed":
        ev, clocks, rops, lazy, settled = rtl_cost(r)
        old = RTL_CALM_CLOCKS + RTL_CLOCKS_PER_EVENT * ev           # core before the calm-tick skip
        sp = np.array([s.sum() for s in r.trace["spike"]])
        row.update(events=int(ev.sum()), spikes=int(sp.sum()), max_events_tick=int(ev.max()),
                   rtl_clocks_mean=float(clocks.mean()), rtl_clocks_max=int(clocks.max()),
                   rtl_clocks_mean_noskip=float(old.mean()), rtl_ops_mean=float(rops.mean()),
                   rtl_ops_noskip_mean=float(lazy.mean() + 128), skip_frac=float((settled & (ev == 0)).mean()),
                   event_ticks_frac=float((ev > 0).mean()))
        row["clock_hist"] = ";".join(f"{c}:{k}" for c, k in zip(*np.unique(clocks, return_counts=True)))
        ev_counts = np.bincount(ev, minlength=1)
    if seed == SEEDS[0] and (kind, p.push_id) in TRACE_PICKS:
        trace = {"error_mm": e.astype(np.float32), "force_n": np.linalg.norm(log["f_push"], axis=1).astype(np.float32),
                 "ops": ops.astype(np.float32), "onset": on, "end": end,
                 "tau_reflex": np.asarray(log["tau_res"], np.float32), "tau_teacher": np.asarray(log["tau_teacher"], np.float32)}
        if name.removesuffix(" arm") == "SNN fixed":
            trace.update(on=np.array(r.trace["on"], np.uint8), off=np.array(r.trace["off"], np.uint8),
                         spike=np.array(r.trace["spike"], bool), acc=np.array(r.trace["acc"], np.int32))
    return row, trace, ev_counts


def main():
    import sys
    from osc import DT
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "dev":
        from scripts.mlp import development_cases
        from disturbance import press_pushes
        cases = development_cases([100], DT) + [(100, "press", p) for p in press_pushes(100, DT)]
        jobs = [(s, k, p, c) for s, k, p in cases for c in CONTROLLERS]
        print(f"DEV: {len(cases)} validation pushes × {len(CONTROLLERS)} controllers = {len(jobs)} episodes")
        rows = [r for r, _, _ in parallel(run_one, jobs, 8)]
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(OUT / "episodes_dev.csv", "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)
        print("wrote", OUT / "episodes_dev.csv")
        return
    if len(sys.argv) > 1 and sys.argv[1] in ("bodies", "bodies-arm", "energy"):
        from dataclasses import replace
        ctrls = {"bodies": BODY_CONTROLLERS, "bodies-arm": ARM_CONTROLLERS, "energy": ENERGY_CONTROLLERS}[sys.argv[1]]
        base = [c for c in heldout_cases(SEEDS, DT) if c[1] != "quiet"]
        cases = [(s, k, replace(p, body=b)) for b in BODIES for s, k, p in base]
        jobs = [(s, k, p, c) for s, k, p in cases for c in ctrls]
        print(f"BODIES: {len(base)} test pushes × {len(BODIES)} bodies × {len(ctrls)} controllers = {len(jobs)} episodes")
        res = parallel(run_one, jobs, 8)
        rows = [r for r, _, _ in res]
        name = {"bodies": "episodes_bodies.csv", "bodies-arm": "episodes_bodies_arm.csv",
                "energy": "episodes_energy.csv"}[sys.argv[1]]
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(OUT / name, "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)
        traces = {}
        for (row, tr, _), (s, k, p, c) in zip(res, jobs):
            if tr is not None:
                for key, val in tr.items():
                    traces[f"{p.body}|{k}{p.push_id}|{c}|{key}"] = np.asarray(val)
        np.savez_compressed(OUT / name.replace("episodes", "traces").replace(".csv", ".npz"), **traces)
        print("wrote", OUT / name)
        return
    cases = heldout_cases(SEEDS, DT)
    jobs = [(s, k, p, c) for s, k, p in cases for c in CONTROLLERS]
    print(f"{len(cases)} test pushes × {len(CONTROLLERS)} controllers = {len(jobs)} episodes")
    res = parallel(run_one, jobs, 8)

    rows = [r for r, _, _ in res]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

    traces = {}
    for (row, tr, _), (s, k, p, c) in zip(res, jobs):
        if tr is not None:
            for name, val in tr.items():
                traces[f"{k}{p.push_id}|{c}|{name}"] = np.asarray(val)
    np.savez_compressed(OUT / "traces.npz", **traces)

    hist = np.zeros(1, np.int64)
    for _, _, h in res:
        if h is not None:
            hist = np.pad(hist, (0, max(0, len(h) - len(hist))))
            hist[:len(h)] += h
    with open(OUT / "event_hist.csv", "w") as f:
        f.write("events_per_tick,ticks\n" + "".join(f"{i},{n}\n" for i, n in enumerate(hist) if n))
    json.dump({"seeds": SEEDS, "controllers": CONTROLLERS, "n_pushes": len(cases)}, open(OUT / "meta.json", "w"))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
