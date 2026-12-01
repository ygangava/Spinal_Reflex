"""Golden vectors for the ARM-trained SNN (models/snn_arm.npz), so the unchanged RTL can be re-verified with new ROMs.

  python -m scripts.arm_golden     → runs/golden_arm/{link5_clean, hand_clean, link5_dq0.001}/
  python -m scripts.arm_golden 8   → same episodes with the acc leak (ACC_SHIFT 8), dirs suffixed _leak8

Same export_golden as reflex_snn.snn_fixed (same file formats), different model and episodes:
  link5_clean    sustained push (val seed 100, case 0) moved to link5, clean sensors
  hand_clean     same push on the hand, clean
  link5_dq0.001  link5 push with dq noise σ = 1e-3 and the 6σ floor (large folded W_in, like runs/golden/dq0.001)
The RTL doesn't change between models: only the hex ROM contents (and params.svh's N_TICKS) do.
"""
from dataclasses import replace

import numpy as np

from reflex_snn.snn import SNNModel
from reflex_snn.snn_fixed import SNNFixedModel, SNNFixedReflex, export_golden

MODEL = "models/snn_arm.npz"
OUT = "runs/golden_arm"


def make(dq, acc_shift=0):
    from osc import DT
    from reflexes.reflex import NoisyObs
    from reflexes.delta_mlp_reflex import feature_noise
    q = dq * DT / np.sqrt(2)
    floor = 6 * feature_noise(q, dq, DT) if dq > 0 else None      # same floor rule as snn_fixed._make
    inner = SNNFixedReflex(SNNFixedModel(SNNModel.load(MODEL), floor, acc_shift=acc_shift))
    return NoisyObs(inner, q_std=q, dq_std=dq, seed=0), inner


if __name__ == "__main__":
    import sys
    from osc import run_episode, DT
    shift = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    sfx = f"_leak{shift}" if shift else ""
    from disturbance import sustained_pushes
    base = sustained_pushes(100, DT)[0]
    for name, body, dq in (("link5_clean", "link5", 0.0), ("hand_clean", "hand", 0.0), ("link5_dq0.001", "link5", 1e-3)):
        p = replace(base, body=body)
        r, inner = make(dq, shift)
        run_episode(p, t_end=(p.end_tick + round(0.6 / DT)) * DT, reflex=r, reflex_delay=1)
        out = export_golden(inner, f"{OUT}/{name}{sfx}")
        ev = sum(int(a.sum() + b.sum()) for a, b in zip(inner.trace["on"], inner.trace["off"]))
        print(f"exported {out}: {len(inner.trace['acc'])} ticks, {ev} events, "
              f"{int(np.array(inner.trace['spike']).sum())} spikes, W_in max {np.abs(inner.fm.w_in_rom).max()}")
