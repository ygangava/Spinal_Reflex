"""Bit-exact fixed-point SNN: the golden model, i.e. the RTL spec (Lesson 8).

Integers only (int64 NumPy arrays holding scaled values), from the event counts onwards. Every operation here
must have one SystemVerilog equivalent, and the RTL must reproduce these bits tick by tick.

Float side (snn.py)              Fixed side (this file)
  SNNModel  ──── quantize once ──►  SNNFixedModel (int weights + formats)
  SNNReflex                         SNNFixedReflex   (same features + encoder, int network)
  snn_step                          snn_step_fixed
"""
import numpy as np

from reflexes.reflex import Reflex
from reflexes.mlp_reflex import CausalFeatures
from reflexes.encoder import SendOnDelta
from reflex_snn.snn import SNNModel


# frac = fraction bits (LSB = 2**-frac), total = all bits incl. sign. Decided 2026-11-29 (SNN_LEARN.md 8.2).
FMT = {
    "w_in":  dict(frac=6,  total=16),   # Q9.6. Floor ratio folded in first (max ~476). << (12 - 6) into v's LSB
    "v":     dict(frac=12, total=24),   # Q11.12, ±2048. Measured [-548, +258]: full range kept (deep negative v = learned inhibition)
    "w_out": dict(frac=16, total=16),   # ±0.5 (max 0.072). Same LSB as acc; sign-extended for the add
    "acc":   dict(frac=16, total=24),   # Q7.16. Also clamped per joint to ±floor(acc_limit · 2**16)
}
LEAK_SHIFT = 4   # beta = 1 - 2**-LEAK_SHIFT; round leak: v - ((v + 8) >> LEAK_SHIFT), no multiplier


# ---------------------------------------------------------------- primitives

def sat(x, total_bits):
    """Clamp a signed int array to total_bits (two's complement range). RTL: a saturating adder.
    value that's too big sticks at the max instead of wrapping around to a huge neg num
    """
    lo = -2**(total_bits-1)
    hi = 2**(total_bits-1) - 1
    return np.clip(x, lo, hi)


def quantize(x, frac_bits, total_bits):
    """Float → int64: scale by 2**frac_bits, round to nearest, saturate."""
    # turns on
    #  np.round rounds half to even.
    # Does it matter which rounding you pick, as long as it's fixed?
    #
    # What it's for: turning trained float weights (and the acc limits) into the integers the FPGA stores.
    # Called once, when SNNFixedModel is built. Never per tick: the network itself only ever sees integers.
    #
    # Example, W_in in Q9.6 (frac 6, total 16), so 1.0 = 2**6 = 64:
    #   quantize(0.3, 6, 16)     → 0.3 · 64 = 19.2    → round → 19     (hardware's weight is 19/64 = 0.297)
    #   quantize(-1.15, 6, 16)   → -73.6              → round → -74
    #   quantize(1000.0, 6, 16)  → 64000              → too big for 16 bits → sat → 32767 (= 511.98)
    #
    # Rounding: half-to-even only differs from "round half up" on exact .5 cases (rare for trained weights).
    # It doesn't need to match the RTL: the RTL never rounds weights, it loads these integers from the hex file.
    # It only has to stay the same, so the ROMs are reproducible (the decision sweeps used np.round too).
    scaled = np.round(np.asarray(x, dtype=float) * 2**frac_bits)   # e.g. 0.3 → 19.0 (still a float)
    return sat(scaled.astype(np.int64), total_bits)                # → int64, clamped to the format's range


def dequantize(q, frac_bits):
    """int → float. Only for analysis and the final torque; never inside the network."""
    # What it's for: the one place an integer leaves the network. SNNFixedReflex uses it once per tick to turn
    # acc into a float torque the simulator understands (then × y_scale). Also handy for printing v or weights.
    # On the FPGA this step doesn't exist: the torque register goes out as raw bits; its format IS the meaning.
    #
    # Example, acc in Q7.16 (frac 16), so 1.0 = 2**16 = 65536:
    #   dequantize(65536, 16)   → 1.0
    #   dequantize(-32768, 16)  → -0.5
    #   dequantize(19, 6)       → 0.296875   (the W_in weight from quantize's example: shows the rounding error)
    return np.asarray(q, dtype=float) / 2**frac_bits


# ---------------------------------------------------------------- one tick (same order as lif_step / snn_step)
# The forward pass

# The three passes of one tick, in RTL order (Lesson 1.4): leak pass → event loop → fire pass.
ONE = 1 << FMT["v"]["frac"]       # v has 12 fraction bits, so 1.0 = 4096
HALF = 1 << (LEAK_SHIFT - 1)      # 8 --- adding 8 here makes it so we round to nearest rather than just rounding down


def leak_fixed(v):
    """Leak pass: v loses 1/16 of itself. Can't overflow (|result| <= |v|), so no saturation needed."""
    # v − v/16 = v × (1 − 1/16) = v × (16/16 − 1/16) = v × 15/16 = v × 0.9375
    # Round leak (decision 3): (v + 8) >> 4 = v/16 rounded to nearest, so v loses 1/16 of itself (× 0.9375).
    # `>>` on signed ints is arithmetic (keeps the sign): SystemVerilog `>>>` on a `signed` value.
    return v - ((v + HALF) >> LEAK_SHIFT)


def fire_fixed(v):
    """Fire pass: spike where v >= 1.0, subtract 1.0 there. Returns (v_new, spike bool)."""
    spike = v >= ONE                  # >=, same as lif_step
    return v - ONE * spike, spike     # subtract reset (bool → 0/1)


# def lif_step_fixed(v, current):
#     """One neuron tick with a single input add (handy for small tests like P1). Returns (v_new, spike bool).

#     Same as layer_step_fixed with exactly one event: leak → saturating add → fire.
#     """
#     v_new = sat(leak_fixed(v) + current, FMT["v"]["total"])      # 24-bit register
#     return fire_fixed(v_new)


def layer_step_fixed(v, on, off, w_in_q):
    # Saturate after every row-add, like the RTL: v lives in a 24-bit RAM and is written back after each event.
    # Event order is part of the spec: channel 0..55 (ON 0–27, then OFF 28–55). 
    # The RTL's event FIFO
    # must use the same order.  though really shouldn't be a affect

    counts = np.concatenate([on,off])

    # split the lif_step into leak pass /per-add sat/ fire pass so we sat at every step
    v_new = leak_fixed(v)                                         # 1. leak pass (all 64)
    # current = counts @ w_in_q     
    for e in np.flatnonzero(counts):                              # 2. event loop: only channels with events
        for _ in range(counts[e]):                                #    count 3 → add the row 3 times, no multiply
            v_new = sat(v_new + w_in_q[e], FMT["v"]["total"])     #    64 saturating adds (one per neuron)
    v_new, spike = fire_fixed(v_new)                              # 3. fire pass

    ops = 64 * int(counts.sum())
    return v_new, spike, ops

def output_step_fixed(acc, spike, w_out_q, acc_limit_q):
    """acc += W_out row of each neuron that spiked, clamped per joint after every add. Returns (acc_new, ops).

    acc (7,) int64 in acc's format; spike (64,) bool; w_out_q (64, 7) int64; acc_limit_q (7,) int64.
    """
    # Your version (from snn.py):
    #   acc_new = acc + w_out[spike].sum(axis = 0)   → now one clamped add per spiking neuron (w_out → w_out_q)
    #   ops = 7*int((spike.sum()))                   → kept
    #
    # For each spiking neuron (0..63): acc += its W_out row, then clamp each joint to ±acc_limit_q. Same as RTL.
    acc_new = acc.copy()                                         # don't modify the caller's acc
    for i in np.flatnonzero(spike):                              # only neurons that spiked: silent ones cost 0
        acc_new = np.clip(acc_new + w_out_q[i], -acc_limit_q, acc_limit_q)   # 7 saturating adds with each jiont's limit (based off the torque limits 87/12)
    ops = 7*int((spike.sum()))
    return acc_new, ops


def acc_leak_fixed(acc, acc_shift):
    """Output leak, start of every tick: acc -= acc >> s (floor shift, arithmetic). s = 0 → off (non-leaky acc).
    Time constant ≈ 2**s ticks. Magnitude never grows, so no clamp needed. Floor → positive acc stalls at 0..2**s-1,
    negative acc decays all the way to 0 (asymmetry ≤ 2**s - 1 LSB, negligible)."""
    return acc - (acc >> acc_shift) if acc_shift else acc


def snn_step_fixed(v, acc, on, off, w_in_q, w_out_q, acc_limit_q, acc_shift=0):
    """One full tick. Returns (v, acc, spike, ops). ops excludes the 7-op acc leak (counted by the caller)."""
    acc = acc_leak_fixed(acc, acc_shift)                          # 0. acc leak (before this tick's OUT adds)
    v_new, spike, ops1 = layer_step_fixed(v, on, off, w_in_q)
    acc_new, ops2 = output_step_fixed(acc, spike, w_out_q, acc_limit_q)
    ops = ops1+ops2
    
    return v_new, acc_new, spike, ops

# ---------------------------------------------------------------- model + reflex

class SNNFixedModel:
    """Quantized copy of an SNNModel. Holds int weights, the formats, and the float scales needed at the edges."""

    def __init__(self, model: SNNModel, floor=None, fmt=FMT, acc_shift=0, *,
                 acc_hold_ticks=0, acc_rearm_ticks=512):
        # Runs once, offline. Output = the integers that go in the FPGA's ROMs.
        if acc_hold_ticks < 0:
            raise ValueError("Output hold duration cannot be negative")
        if acc_hold_ticks and (acc_shift <= 0 or acc_rearm_ticks < acc_hold_ticks):
            raise ValueError("Output hold needs a positive leak shift and a rearm interval at least as long as the hold")

        # The shift leak only equals the trained neuron if beta is exactly 1 - 2**-4
        if model.beta != 1 - 2**-LEAK_SHIFT:
            raise ValueError(f"beta {model.beta} != 1 - 2**-{LEAK_SHIFT}: the shift leak would be a different neuron")

        # Encoder thresholds, same as SNNReflex (snn.py:91)
        theta_k = model.k * model.x_scale                              # (28,) what training used
        theta = theta_k if floor is None else np.maximum(theta_k, floor)

        # Exact fold (decision 5): scale each channel's W_in row by θ/θ_k, THEN quantize. No floor → ratio 1.
        ratio = theta / theta_k
        w_in_folded = model.w_in * np.r_[ratio, ratio][:, None]       # ON rows and OFF rows get the same ratio

        # W_in ROM: Q9.6, 16 bits. Refuse instead of silently saturating a weight.
        fi, fv = fmt["w_in"], fmt["v"]
        if np.abs(w_in_folded).max() * 2**fi["frac"] > 2**(fi["total"] - 1) - 1:
            raise ValueError("folded W_in doesn't fit the w_in format (floor too high?)")
        self.w_in_rom = quantize(w_in_folded, fi["frac"], fi["total"])   # (56, 64): what goes in w_in.hex
        self.w_in_q = self.w_in_rom << (fv["frac"] - fi["frac"])         # << 6 into v's LSB (wires in RTL)

        # W_out ROM: frac 16, 16 bits. Same LSB as acc, so no shift.
        fo = fmt["w_out"]
        if np.abs(model.w_out).max() * 2**fo["frac"] > 2**(fo["total"] - 1) - 1:
            raise ValueError("W_out doesn't fit the w_out format")
        self.w_out_q = quantize(model.w_out, fo["frac"], fo["total"])    # (64, 7): what goes in w_out.hex

        # Per-joint acc clamp in acc's format. floor() so the integer limit never exceeds the float one.
        acc_limit = model.torque_limit / model.y_scale                  # (7,), same as SNNReflex
        self.acc_limit_q = np.floor(acc_limit * 2**fmt["acc"]["frac"]).astype(np.int64)

        # Kept for the reflex (encoder + final torque) and for export
        self.model, self.theta, self.fmt = model, theta, fmt
        self.acc_shift = acc_shift                                      # output leak, 0 = off (see acc_leak_fixed)
        self.acc_hold_ticks = acc_hold_ticks
        self.acc_rearm_ticks = acc_rearm_ticks


class SNNFixedReflex(Reflex):
    """Fixed-point SNN in the simulator, with a float feature encoder on the host.

    Constant output leakage matches the RTL. The optional spike-triggered
    output hold is a closed-loop simulation experiment.
    """
    name = "snn_fixed"

    def __init__(self, fixed_model: SNNFixedModel):
        self.fm = fixed_model
        m = fixed_model.model
        # Host side, identical to SNNReflex: features → send-on-delta events. The FPGA's input is these counts.
        self.features = CausalFeatures(m.metadata["features"], float(m.metadata["dt"]),
                                       m.metadata.get("torque_ref", "hold"))
        self.enc = SendOnDelta(fixed_model.theta)
        self.reset()

    def reset(self):
        self.features.reset()
        self.enc.reset()
        self.v = np.zeros(64, dtype=np.int64)       # membrane RAM, Q11.12
        self.acc = np.zeros(7, dtype=np.int64)      # torque registers, Q7.16
        self.torque = np.zeros(7)
        self.ops_lazy = []                          # adds per tick (input + output); eager = + 64
        self._hold_remaining = 0
        self._quiet_ticks = self.fm.acc_rearm_ticks   # the first spike can start a hold immediately
        # Golden-vector trace, one entry per tick: what goes into the FPGA and what must come out
        self.trace = {"on": [], "off": [], "spike": [], "acc": [], "v": []}

    def compute(self, obs, priv=None):
        on, off = self.enc.step(self.features.step(obs))          # host: float features → int counts
        fm = self.fm
        acc_shift = 0 if self._hold_remaining else fm.acc_shift
        self.v, self.acc, spike, ops = snn_step_fixed(              # FPGA: one tick, integers only
            self.v, self.acc, on, off, fm.w_in_q, fm.w_out_q, fm.acc_limit_q, acc_shift)
        if fm.acc_hold_ticks:
            # A spike after a quiet gap starts a single hold from the next tick.
            # Later spikes cannot extend it, so output decay resumes even if the
            # arm or the reflex's own torque changes keep generating activity.
            if self._hold_remaining:
                self._hold_remaining -= 1
            if spike.any():
                if self._quiet_ticks >= fm.acc_rearm_ticks:
                    self._hold_remaining = fm.acc_hold_ticks
                self._quiet_ticks = 0
            elif self._quiet_ticks < fm.acc_rearm_ticks:
                self._quiet_ticks += 1
        self.ops_lazy.append(ops)

        for k, x in (("on", on), ("off", off), ("spike", spike), ("acc", self.acc), ("v", self.v)):
            self.trace[k].append(np.array(x, copy=True))

        # The only float step: acc bits → N·m for the sim (on the FPGA, acc just goes out as bits)
        self.torque = dequantize(self.acc, fm.fmt["acc"]["frac"]) * fm.model.y_scale
        return self.torque, self.torque.copy()


# ---------------------------------------------------------------- golden vectors for the SystemVerilog TB

def to_hex(q, total_bits):
    """Signed ints → two's complement hex strings, one per value ($readmemh format)."""
    # Two's complement = keep only the low total_bits bits: -3 in 16 bits → 0xFFFD.
    # Example: to_hex([-3, 19], 16) → ["fffd", "0013"]
    mask = (1 << total_bits) - 1
    digits = (total_bits + 3) // 4                                  # 16 bits → 4 hex digits, 24 → 6
    return [f"{int(x) & mask:0{digits}x}" for x in np.asarray(q, dtype=np.int64).ravel()]


def export_golden(reflex: SNNFixedReflex, out_dir):
    """Write weight ROMs (w_in, w_out) and per-tick vectors (events in, spikes, acc out) as .hex/.mem files."""
    if reflex.fm.acc_hold_ticks:
        raise ValueError("RTL export supports constant accumulator leakage only")
    # Layout: one value per line, flattened row-major, so the TB reads each file into a 1-D array with $readmemh
    # and indexes it as [row * n_cols + col].
    #
    #   file            lines        width  address               what
    #   w_in.hex        56·64        16 b   e·64 + i              ROM: channel e, neuron i (Q9.6)
    #   w_out.hex       64·7         16 b   i·7 + j               ROM: neuron i, joint j (frac 16)
    #   w_out_row.hex   64           112 b  i                     same ROM, one row per neuron, joint 0 in the LSBs (RTL)
    #   acc_limit.hex   7            24 b   j                     per-joint clamp
    #   events.hex      T·56         8 b    t·56 + e              INPUT: count on channel e at tick t
    #   spike.hex       T            64 b   t                     EXPECT: bit i = neuron i spiked
    #   acc.hex         T·7          24 b   t·7 + j               EXPECT: acc after tick t
    #   v.hex           T·64         24 b   t·64 + i              EXPECT: v after tick t (stronger check)
    #   params.svh      —            —      —                     sizes + formats as SV localparams
    from pathlib import Path
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fm, tr, fmt = reflex.fm, reflex.trace, reflex.fm.fmt
    T = len(tr["acc"])

    def write(name, lines):
        (out / name).write_text("\n".join(lines) + "\n")

    # Weight ROMs: the stored formats (w_in at .6, not the << 6 version; the shift is wires in RTL)
    write("w_in.hex", to_hex(fm.w_in_rom, fmt["w_in"]["total"]))
    write("w_out.hex", to_hex(fm.w_out_q, fmt["w_out"]["total"]))
    # Row layout for the RTL: one read gives all 7 joints of a neuron (no i*7 multiply, BRAM-friendly). Joint 6 first in
    # the string = most significant bits, so bits [16j+15 : 16j] hold joint j.
    w_out_hex = np.array(to_hex(fm.w_out_q, fmt["w_out"]["total"])).reshape(fm.w_out_q.shape)
    write("w_out_row.hex", ["".join(row[::-1]) for row in w_out_hex])
    write("acc_limit.hex", to_hex(fm.acc_limit_q, fmt["acc"]["total"]))

    # Inputs: event counts per tick, ON 0–27 then OFF 28–55 (same order as layer_step_fixed)
    counts = np.concatenate([np.array(tr["on"]), np.array(tr["off"])], axis=1)   # (T, 56)
    if counts.max() > 255:
        raise ValueError(f"event count {counts.max()} doesn't fit 8 bits")
    write("events.hex", to_hex(counts, 8))

    # Expected outputs
    spikes = np.array(tr["spike"])                                  # (T, 64) bool → one 64-bit mask per tick
    # int(i): numpy int64 `1 << 63` overflows to negative → "-6fff…" breaks $readmemh (found by the RTL replay)
    write("spike.hex", [f"{sum(1 << int(i) for i in np.flatnonzero(row)):016x}" for row in spikes])
    write("acc.hex", to_hex(np.array(tr["acc"]), fmt["acc"]["total"]))
    write("v.hex", to_hex(np.array(tr["v"]), fmt["v"]["total"]))

    # Sizes and formats for the TB / RTL, so nothing is typed in twice
    write("params.svh", [
        f"localparam int N_TICKS   = {T};",
        "localparam int N_IN      = 56;",
        "localparam int N_HID     = 64;",
        "localparam int N_OUT     = 7;",
        f"localparam int W_IN_W    = {fmt['w_in']['total']};   // w_in frac {fmt['w_in']['frac']}",
        f"localparam int V_W       = {fmt['v']['total']};   // v frac {fmt['v']['frac']}",
        f"localparam int W_OUT_W   = {fmt['w_out']['total']};   // w_out frac {fmt['w_out']['frac']}",
        f"localparam int ACC_W     = {fmt['acc']['total']};   // acc frac {fmt['acc']['frac']}",
        f"localparam int IN_SHIFT  = {fmt['v']['frac'] - fmt['w_in']['frac']};   // w_in << IN_SHIFT into v's LSB",
        f"localparam int LEAK_SHIFT = {LEAK_SHIFT};",
        f"localparam int ACC_SHIFT = {getattr(fm, 'acc_shift', 0)};   // acc -= acc >>> ACC_SHIFT each tick, 0 = off",
    ])
    return out


# ---------------------------------------------------------------- main: check fixed vs float, then export
#   python -m reflex_snn.snn_fixed                 closed-loop check (val seed 100) + golden export
#   python -m reflex_snn.snn_fixed --export-only   just the golden export (~seconds)

GOLDEN_DIR = "runs/golden"                 # gitignored: regenerate with one command after any retrain
OPERATING_POINTS = [0.0, 1e-3]             # dq noise σ (rad/s): clean, and the realistic floor (decision 5)


def _make(dq, fixed):
    """Float or fixed SNN for noise level dq (with the 6σ floor when dq > 0), wrapped in sensor noise."""
    from osc import DT
    from reflexes.reflex import NoisyObs
    from reflex_snn.snn import SNNReflex
    from reflexes.delta_mlp_reflex import feature_noise
    m = SNNModel.load("models/snn.npz")
    q = dq * DT / np.sqrt(2)                                     # q noise tied to dq, as in noise_sweep
    floor = 6 * feature_noise(q, dq, DT) if dq > 0 else None     # same floor rule as noise_sweep
    inner = SNNFixedReflex(SNNFixedModel(m, floor)) if fixed else SNNReflex(m, floor)
    return NoisyObs(inner, q_std=q, dq_std=dq, seed=0), inner


def _eval_one(job):
    """One episode, float and fixed, same push and same noise seed. Returns peak and AUC for each."""
    from osc import run_episode, DT
    kind, p, dq, seed = job
    out = {"kind": kind, "dq": dq}
    for name, fixed in (("float", False), ("fixed", True)):
        r, _ = _make(dq, fixed)
        r.seed = seed                                            # paired noise: same seed for float and fixed
        log = run_episode(p, t_end=(p.end_tick + round(0.6 / DT)) * DT, reflex=r, reflex_delay=1)
        e = 1000 * np.linalg.norm(log["e_p"], axis=1)[p.onset_tick:]
        out[name] = (e.max(), e.sum() * DT)
    return out


if __name__ == "__main__":
    import argparse
    from osc import run_episode, DT
    from disturbance import sustained_pushes
    from scripts.mlp import parallel, development_cases

    ap = argparse.ArgumentParser()
    ap.add_argument("--export-only", action="store_true")
    args = ap.parse_args()

    # 1. Closed-loop check: does the integer SNN still do the job? (decision sweeps: within ~5% of float)
    if not args.export_only:
        cases = development_cases([100], DT)                     # validation seed, not test
        jobs = [(kind, p, dq, 1000 * i) for i, (_, kind, p) in enumerate(cases) for dq in OPERATING_POINTS]
        rows = parallel(_eval_one, jobs, 4)
        print(f"{'dq':>6} {'kind':10} {'float peak':>10} {'fixed peak':>10} {'float auc':>9} {'fixed auc':>9}")
        for dq in OPERATING_POINTS:
            for kind in ("sustained", "impact"):
                rr = [r for r in rows if r["dq"] == dq and r["kind"] == kind]
                m = lambda name, i: np.mean([r[name][i] for r in rr])
                print(f"{dq:6g} {kind:10} {m('float', 0):10.2f} {m('fixed', 0):10.2f} "
                      f"{m('float', 1):9.3f} {m('fixed', 1):9.3f}")

    # 2. Golden vectors: one sustained push (val seed 100, case 0) per operating point.
    #    Same RTL for both; only the ROM files differ (small weights clean, large ones with the floor).
    p = sustained_pushes(100, DT)[0]
    for dq in OPERATING_POINTS:
        r, inner = _make(dq, fixed=True)
        run_episode(p, t_end=(p.end_tick + round(0.6 / DT)) * DT, reflex=r, reflex_delay=1)
        out = export_golden(inner, f"{GOLDEN_DIR}/{'clean' if dq == 0 else f'dq{dq:g}'}")
        n_spk = int(np.array(inner.trace["spike"]).sum())
        print(f"exported {out}: {len(inner.trace['acc'])} ticks, {n_spk} spikes, "
              f"W_in max {np.abs(inner.fm.w_in_rom).max()}")
