# Directed golden vectors: synthetic event patterns that force the corner cases the recorded episodes never reach.
# Run from the project root: python -m scripts.golden_directed  →  runs/golden/directed/, directed_skip/, directed_leak8/
#
# Why: the replay of real episodes left coverage HOLES (v saturation, acc clamp, v exactly at threshold), and bug
# injection showed bugs hide exactly there. Real pushes are too gentle to reach these, so we write the stimulus by hand.
#
# Reference independence is kept: the stimulus is hand-made, but the EXPECTED values still come from the golden
# model (snn_step_fixed), never from this script's own math. The script only searches the ROM for weights that make
# each corner reachable, then checks (stats below) that the corner really happened.
#
# Weights = the real trained network with the dq 1e-3 floor fold (same ROMs as runs/golden/dq0.001): its W_in is large
# enough (max ~3048 at .6) to saturate v quickly.
from types import SimpleNamespace

import numpy as np

from reflex_snn import snn_fixed as F

OUT = "runs/golden/directed"
N_IN, N_HID = 56, 64
V_MAX, V_MIN, ONE = 2**23 - 1, -2**23, 4096


def build_ticks(w_rom):
    """List of (name, counts[56]) per tick. Each phase targets one hole."""
    ticks = []
    calm = np.zeros(N_IN, int)

    # A. v lands EXACTLY on the threshold (kills `>` vs `>=`).
    #    From reset v = 0: leak(0) = 0, then k events of weight w add k·w·64. Pick w·k = 64 → v = 4096 before fire.
    cand = [(w_rom[c, n], c, n) for c in range(N_IN) for n in range(N_HID) if w_rom[c, n] in (64, 32, 16, 8, 4, 2, 1)]
    w, c_eq, n_eq = max(cand)                                   # biggest such weight → fewest events
    a = calm.copy(); a[c_eq] = 64 // w
    ticks.append(("A exact threshold", a))
    ticks += [("calm", calm)] * 3

    # B. v saturation, both directions, per add (kills "no saturation").
    #    Channel with the largest positive weight ×255, then the most negative ×255, then both in one tick
    #    (order matters with per-add saturation: lower channel first).
    c_pos = int(np.unravel_index(np.argmax(w_rom), w_rom.shape)[0])
    c_neg = int(np.unravel_index(np.argmin(w_rom), w_rom.shape)[0])
    b1 = calm.copy(); b1[c_pos] = 255
    b2 = calm.copy(); b2[c_neg] = 255
    b3 = calm.copy(); b3[c_pos] = 255; b3[c_neg] = 255
    ticks += [("B sat +", b1), ("B sat -", b2), ("B sat both", b3)]

    # C. acc clamp (kills "no clamp"). Saturated neurons spike every tick (−4096 per tick from ~8.4M), and acc
    #    never leaks → the joint sums ramp until they hit the per-joint limit. Alternate drive to hit both signs.
    c1 = calm.copy(); c1[c_pos] = 40
    c2 = calm.copy(); c2[c_neg] = 40
    ticks += [("C clamp +drive", c1)] * 40 + [("C clamp -drive", c2)] * 80

    # D. every channel once in one tick (widest channel mix), then calm tail (acc holds, v leaks back).
    ticks += [("D all channels", np.ones(N_IN, int))] + [("calm tail", calm)] * 20
    return ticks, dict(c_eq=c_eq, n_eq=n_eq, w_eq=int(w), c_pos=c_pos, c_neg=c_neg)


def run(fm, ticks):
    """Golden model over the ticks. Returns the trace (expected values) + corner-case hit counts."""
    v, acc = np.zeros(N_HID, np.int64), np.zeros(7, np.int64)
    tr = {"on": [], "off": [], "spike": [], "acc": [], "v": []}
    hits = dict(sat_pos=0, sat_neg=0, at_one=0, clamp_pos=0, clamp_neg=0)
    ash = getattr(fm, "acc_shift", 0)
    for _, counts in ticks:
        acc_l = F.acc_leak_fixed(acc, ash)              # output leak at tick start (no-op when s = 0)
        # stats only (same loop shape as layer_step_fixed, to count corner hits; expected values come from F below)
        x = F.leak_fixed(v)
        for e in np.flatnonzero(counts):
            for _ in range(counts[e]):
                s = x + fm.w_in_q[e]
                hits["sat_pos"] += int((s > V_MAX).sum()); hits["sat_neg"] += int((s < V_MIN).sum())
                x = np.clip(s, V_MIN, V_MAX)
        hits["at_one"] += int((x == ONE).sum())
        a = acc_l.copy()
        for i in np.flatnonzero(x >= ONE):
            s = a + fm.w_out_q[i]
            hits["clamp_pos"] += int((s > fm.acc_limit_q).sum()); hits["clamp_neg"] += int((s < -fm.acc_limit_q).sum())
            a = np.clip(s, -fm.acc_limit_q, fm.acc_limit_q)

        # expected values: the golden model itself
        v, acc, spike, _ = F.snn_step_fixed(v, acc, counts[:28], counts[28:], fm.w_in_q, fm.w_out_q, fm.acc_limit_q, ash)
        for k, val in (("on", counts[:28]), ("off", counts[28:]), ("spike", spike), ("acc", acc), ("v", v)):
            tr[k].append(np.array(val, copy=True))
    return tr, hits


def export_skip_case():
    """Synthetic-weight vectors for the calm-tick skip (runs/golden/directed_skip).

    The trained ROMs never produce "a tick with spikes, then a skipped tick" (all v must land on a leak fixed point
    right after firing), so a bug that forgets to clear `spike` on a skipped tick went undetected. With hand-made
    weights it's easy: channel 0 adds exactly 4096 to neuron 0 only → it fires, v → 0, every v is settled → the next
    calm tick is skipped and spike must read 0. Channel 1 adds 3·64 = 192 to neuron 1 (not settled: leak(192) ≠ 192)
    to check that unsettled ticks are NOT skipped. Expected values still come from snn_step_fixed.
    """
    _, inner = F._make(0.0, fixed=True)
    fm0 = inner.fm
    w_rom = np.zeros((N_IN, N_HID), np.int64)
    w_rom[0, 0] = 64                         # 64 × 64 = 4096 = exactly the threshold
    w_rom[1, 1] = 3                          # 192: leaks for many ticks before settling
    w_out = np.zeros((N_HID, 7), np.int64)
    w_out[0] = [100, -100, 50, -50, 25, -25, 10]
    fm = SimpleNamespace(w_in_rom=w_rom, w_in_q=w_rom << 6, w_out_q=w_out, acc_limit_q=fm0.acc_limit_q, fmt=fm0.fmt)
    calm = np.zeros(N_IN, int)
    e0 = calm.copy(); e0[0] = 1
    e1 = calm.copy(); e1[1] = 1
    ticks = [e0, calm, calm, e0, calm, e1] + [calm] * 80 + [e0, calm, calm]
    v, acc = np.zeros(N_HID, np.int64), np.zeros(7, np.int64)
    tr = {"on": [], "off": [], "spike": [], "acc": [], "v": []}
    for counts in ticks:
        v, acc, spike, _ = F.snn_step_fixed(v, acc, counts[:28], counts[28:], fm.w_in_q, fm.w_out_q, fm.acc_limit_q)
        for k, val in (("on", counts[:28]), ("off", counts[28:]), ("spike", spike), ("acc", acc), ("v", v)):
            tr[k].append(np.array(val, copy=True))
    F.export_golden(SimpleNamespace(fm=fm, trace=tr), "runs/golden/directed_skip")
    print(f"exported runs/golden/directed_skip ({len(ticks)} ticks, {int(np.sum(tr['spike']))} spikes)")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "skip":
        export_skip_case()
        raise SystemExit
    _, inner = F._make(1e-3, fixed=True)                        # same fixed model as runs/golden/dq0.001
    fm = inner.fm
    ticks, info = build_ticks(fm.w_in_rom)
    tr, hits = run(fm, ticks)
    print(f"targets: exact threshold ch {info['c_eq']} → neuron {info['n_eq']} (w {info['w_eq']}), "
          f"sat+ ch {info['c_pos']}, sat- ch {info['c_neg']}")
    print(f"{len(ticks)} ticks, {int(np.sum([c.sum() for _, c in ticks]))} events, "
          f"{int(np.sum(tr['spike']))} spikes; corner hits: {hits}")
    missing = [k for k, n in hits.items() if n == 0]
    if missing:                                                 # the stimulus must actually hit its targets
        raise SystemExit(f"directed stimulus missed: {missing}")
    F.export_golden(SimpleNamespace(fm=fm, trace=tr), OUT)
    print(f"exported {OUT}")
    export_skip_case()
    # Same stimulus with the acc leak on (ACC_SHIFT 8): the clamp must still be hit WITH the leak active
    # (real episodes never reach the clamp). Expected values from snn_step_fixed(acc_shift=8).
    fm.acc_shift = 8
    tr, hits = run(fm, ticks)
    print(f"leak 8: {int(np.sum(tr['spike']))} spikes; corner hits: {hits}")
    missing = [k for k, n in hits.items() if n == 0]
    if missing:
        raise SystemExit(f"directed leak stimulus missed: {missing}")
    F.export_golden(SimpleNamespace(fm=fm, trace=tr), OUT + "_leak8")
    print(f"exported {OUT}_leak8")
