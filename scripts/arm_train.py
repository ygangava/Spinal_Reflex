"""Retrain the MLP and the SNN on pushes all over the arm (link3..link7 + hand), not just the hand.

  python -m scripts.arm_train mlp          # → models/mlp_arm.npz, runs/mlp_arm/  (2 DAgger rounds, like scripts.mlp train)
  python -m scripts.arm_train snn          # → models/snn_arm.npz, runs/snn_arm/  (base + DAgger r1 + r2, like the hand SNN)
  python -m scripts.arm_train all
  python -m scripts.arm_train mlp-sizes    # smaller periodic MLPs (hidden 1, 2, 4, 8, 16) → models/mlp_arm_h<h>.npz,
                                           # for the accuracy-vs-energy plot (same recipe, only the hidden size changes)

Same recipe and data budget as the hand models, so the only change is WHERE the pushes land:
  - development pushes (grid impacts + sustained) from train seeds 0..3 and val seed 100, each push assigned to a
    body round-robin (BODIES), so every seed covers every body with both push types;
  - same hyperparameters as the current models: MLP (scripts.mlp defaults), SNN (--w-sustained 5 --w-after 3
    --epochs 80 --noise 1e-4 3e-4 1e-3 3e-3 1e-2, two DAgger rounds).
The existing hand models (models/mlp_history.npz, models/snn.npz) and data (runs/mlp, runs/snn) are never touched:
this script points the training code at new paths instead of editing it. Feature scales (x_scale, y_scale) still
come from the hand MLP, so the encoder thresholds θ = k·x_scale are identical.
"""
import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BODIES = ["link3", "link4", "link5", "link6", "link7", "hand"]
TRAIN_SEEDS, VAL_SEEDS = [0, 1, 2, 3], [100]
MLP_ARM = ROOT / "models/mlp_arm.npz"
SNN_ARM = ROOT / "models/snn_arm.npz"
SNN_RUN = ROOT / "runs/snn_arm"
SNN_ARGS = ["--w-sustained", "5", "--w-after", "3", "--epochs", "80", "--noise", "1e-4", "3e-4", "1e-3", "3e-3", "1e-2"]


from scripts.mlp import development_cases as hand_cases   # captured BEFORE train_mlp patches scripts.mlp's name


def arm_cases(seeds, dt):
    """development_cases, with each push moved to a body round-robin (offset by seed so bodies see all push types)."""
    out = []
    for seed in seeds:
        for i, (s, kind, p) in enumerate(hand_cases([seed], dt)):
            out.append((s, kind, replace(p, body=BODIES[(i + seed) % len(BODIES)])))
    return out


# ---------------------------------------------------------------- MLP
MLP_SIZES = [1, 2, 4, 8, 16]


def train_mlp(workers, hidden=64):
    import scripts.mlp as M
    from reflexes.mlp_reflex import MLPModel
    M.development_cases = arm_cases                      # train() builds its cases through this name
    out = MLP_ARM if hidden == 64 else ROOT / f"models/mlp_arm_h{hidden}.npz"
    run = ROOT / ("runs/mlp_arm" if hidden == 64 else f"runs/mlp_arm_h{hidden}")
    args = argparse.Namespace(features="history", hidden=hidden, train_seeds=TRAIN_SEEDS, val_seeds=VAL_SEEDS, seed=17,
                              epochs=80, rounds=2, batch_size=1024, lr=0.002, output=out, out=run, workers=workers)
    M.train(args)
    m = MLPModel.load(out)
    m.metadata["scope"] = f"home pose; pushes on {', '.join(BODIES)} (round-robin); noise-free simulation"
    m.metadata["bodies"] = BODIES
    m.save(out)


# ---------------------------------------------------------------- SNN
def collect_snn(job):
    """Same as scripts.snn_data.collect_episode, but the DAgger SNN path is part of the job (workers are spawned
    fresh, so a patched module global wouldn't reach them)."""
    from osc import run_episode, DT
    from reflexes.reflex import OracleReflex
    from reflexes.mlp_reflex import features_from_log
    from scripts.snn_data import PRE, POST
    seed, kind, p, controller, snn_path = job
    kw = {"reflex": OracleReflex(), "reflex_delay": 5} if controller == "oracle" else {}
    if controller == "snn":
        from reflex_snn.snn import SNNModel, SNNReflex
        kw = {"reflex": SNNReflex(SNNModel.load(snn_path)), "reflex_delay": 1}
    log = run_episode(p, t_end=(p.end_tick + POST + 10) * DT, **kw)
    x = features_from_log(log, "history", DT)
    y = np.vstack([np.zeros((1, 7)), log["tau_teacher"][:-1]])
    lo, hi = p.onset_tick - PRE, p.end_tick + POST
    drift = np.abs(x[1:lo] - x[0]).max()
    assert drift < 1e-9, f"features moved before the window ({drift:.2e})"
    return dict(x0=x[0], x=x[lo:hi], y=y[lo:hi], seed=seed, kind=kind, push_id=p.push_id,
                controller=controller, onset=PRE, end=PRE + p.dur_ticks)


def snn_collect(tag, controllers, workers):
    import scripts.snn_data as D
    from osc import DT
    from scripts.mlp import parallel
    D.OUT = SNN_RUN                                      # save() writes runs/snn_arm/snn_<name>.npz
    SNN_RUN.mkdir(parents=True, exist_ok=True)
    for split, seeds in (("train", TRAIN_SEEDS), ("val", VAL_SEEDS)):
        jobs = [(s, k, p, c, str(SNN_ARM)) for s, k, p in arm_cases(seeds, DT) for c in controllers]
        name = split if tag is None else f"{split}_{tag}"
        D.save(name, parallel(collect_snn, jobs, workers))
        print(f"saved {SNN_RUN / f'snn_{name}.npz'} ({len(jobs)} episodes)", flush=True)


def snn_fit(extra):
    import json
    import scripts.snn_data as D
    import scripts.snn_train as T
    D.OUT = SNN_RUN                                      # load() reads the arm data
    T.OUT_MODEL, T.OUT_RUN = SNN_ARM, SNN_RUN
    sys.argv = ["snn_train", *SNN_ARGS] + (["--extra", *extra] if extra else [])
    T.main()
    tag = "base" if not extra else extra[-1]
    (SNN_RUN / f"training_{tag}.json").write_text((SNN_RUN / "training.json").read_text())
    from reflex_snn.snn import SNNModel
    m = SNNModel.load(SNN_ARM)
    m.metadata["bodies"] = BODIES
    m.save(SNN_ARM)


def train_snn(workers):
    snn_collect(None, ("none", "oracle"), workers)       # base data: OSC alone + oracle demonstrations
    snn_fit([])
    snn_collect("r1", ("snn",), workers)                 # DAgger 1: the arm SNN drives
    snn_fit(["r1"])
    snn_collect("r2", ("snn",), workers)                 # DAgger 2
    snn_fit(["r1", "r2"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("mlp", "snn", "all", "mlp-sizes"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.what in ("mlp", "all"):
        train_mlp(a.workers)
    if a.what == "mlp-sizes":
        for h in MLP_SIZES:
            train_mlp(a.workers, h)
    if a.what in ("snn", "all"):
        train_snn(a.workers)
