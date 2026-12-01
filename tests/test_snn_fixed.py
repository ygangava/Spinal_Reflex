"""Tests for snn_fixed.py, the golden model. Fast: no MuJoCo, random logs like test_snn.py."""
import numpy as np
import pytest

import reflex_snn.snn_fixed as F
from reflex_snn.snn import lif_step, SNNModel, SNNReflex

V_MAX = 2**23 - 1    # 24-bit v
V_MIN = -2**23


def make_model(seed=0, beta=0.9375, limit=(87., 87, 87, 87, 12, 12, 12)):
    # Same random model as test_snn.make_model: W_in ~ N(0, 0.3), W_out ~ N(0, 0.05), unit scales
    rng = np.random.default_rng(seed)
    return SNNModel(rng.normal(0, 0.3, (56, 64)), rng.normal(0, 0.05, (64, 7)), beta, 0.1,
                    np.ones(28), np.ones(7), np.array(limit),
                    {"dt": 0.001, "features": "history"})


def random_obs(T=80, seed=1):
    # What a reflex sees each tick; random so the encoder fires (same idea as test_snn.random_log/obs_at)
    # Sizes keep event counts small (θ = 0.1 per feature): acc = Δdq/DT, so dq must be tiny or counts explode
    rng = np.random.default_rng(seed)
    size = {"q": 0.2, "dq": 1e-4, "tau_base": 0.2, "tau_applied": 0.2}
    log = {k: rng.normal(0, size[k], (T, 7)) for k in size}
    out = []
    for k in range(T):
        o = {key: log[key][k] for key in ("q", "dq", "tau_base")}
        o["tau_prev"] = log["tau_base"][0] if k == 0 else log["tau_applied"][k - 1]
        out.append(o)
    return out


# ================================================================ primitives

def test_sat_bounds():
    x = np.array([V_MIN - 5, V_MIN, 0, V_MAX, V_MAX + 7], dtype=np.int64)
    assert F.sat(x, 24).tolist() == [V_MIN, V_MIN, 0, V_MAX, V_MAX]


def test_quantize_examples():
    # The examples in quantize's comment
    assert F.quantize(0.3, 6, 16) == 19
    assert F.quantize(-1.15, 6, 16) == -74
    assert F.quantize(1000.0, 6, 16) == 2**15 - 1      # saturates
    assert F.quantize(-1000.0, 6, 16) == -2**15
    assert F.quantize(np.ones(3), 6, 16).dtype == np.int64


def test_dequantize_inverts_quantize_on_the_grid():
    q = np.array([-74, 0, 19, 4096], dtype=np.int64)
    assert np.array_equal(F.quantize(F.dequantize(q, 6), 6, 16), q)


def test_to_hex_twos_complement():
    assert F.to_hex([-3, 19], 16) == ["fffd", "0013"]
    assert F.to_hex([V_MIN, -1, V_MAX], 24) == ["800000", "ffffff", "7fffff"]


# ================================================================ leak / fire / lif

def test_round_leak_values():
    # (v + 8) >> 4 = v/16 rounded to nearest (the table in the chat / SNN_LEARN 8.00)
    v = np.array([40, 39, 24, 7, 2000], dtype=np.int64)
    assert F.leak_fixed(v).tolist() == [37, 37, 22, 7, 1875]


def test_round_leak_is_symmetric():
    # Round leak: -v leaks the same as +v (except exact .5 cases, which round up for both signs)
    v = np.arange(1, 5000, 7, dtype=np.int64)
    v = v[(v % 16) != 8]
    assert np.array_equal(F.leak_fixed(-v), -F.leak_fixed(v))


def test_leak_never_grows_and_stalls_only_tiny_v():
    v = np.arange(-50000, 50000, 13, dtype=np.int64)
    out = F.leak_fixed(v)
    assert np.all(np.abs(out) <= np.abs(v))                 # can't overflow
    stalled = v[(out == v) & (v != 0)]
    assert np.all(np.abs(stalled) <= 8)                     # stall zone is |v| <= 8 LSB = 0.002 of threshold


def test_fire_subtract_reset_at_exact_threshold():
    v, s = F.fire_fixed(np.array([4095, 4096, 9000], dtype=np.int64))
    assert s.tolist() == [False, True, True]
    assert v.tolist() == [4095, 0, 9000 - 4096]             # one spike per tick, the rest stays


# Commented out with lif_step_fixed (unused in snn_fixed.py). P1 is still checked in RTL by tb_pkg.
# def test_lif_p1_matches_float():
#     # P1 with the quantized weight: 0.3 → 19/64. Integer and float must spike on the same ticks.
#     v, vf, a, b = np.zeros(1, np.int64), 0.0, [], []
#     for k in range(60):
#         v, s = F.lif_step_fixed(v, np.int64(19 << 6))
#         vf, sf = lif_step(vf, 19 / 64, 0.9375)
#         a += [k] if s[0] else []
#         b += [k] if sf else []
#     assert a == b and len(a) > 5


# ================================================================ layer / output

def test_layer_equals_matmul_when_no_clamp():
    rng = np.random.default_rng(0)
    w = rng.integers(-5000, 5000, (56, 64)).astype(np.int64)
    on, off = rng.integers(0, 3, 28), rng.integers(0, 3, 28)
    v0 = rng.integers(-40000, 40000, 64).astype(np.int64)
    v, s, ops = F.layer_step_fixed(v0, on, off, w)
    ref = F.fire_fixed(F.leak_fixed(v0) + np.concatenate([on, off]) @ w)
    assert np.array_equal(v, ref[0]) and np.array_equal(s, ref[1])
    assert ops == 64 * int(on.sum() + off.sum())


def test_layer_calm_tick_only_leaks():
    v0 = np.full(64, 3000, np.int64)
    v, s, ops = F.layer_step_fixed(v0, np.zeros(28, int), np.zeros(28, int), np.zeros((56, 64), np.int64))
    assert ops == 0 and not s.any() and np.array_equal(v, F.leak_fixed(v0))


def test_layer_saturates_per_add():
    # Directed clamp test (the SV TB needs the same one): the real data never reaches ±2**23.
    # ch 0: +2**22, count 3 → clamps at V_MAX after the 2nd add. ch 1: -2**22, count 1, added after.
    w = np.zeros((56, 64), np.int64)
    w[0], w[1] = 2**22, -2**22
    on = np.zeros(28, int)
    on[0], on[1] = 3, 1
    v, s, _ = F.layer_step_fixed(np.zeros(64, np.int64), on, np.zeros(28, int), w)
    # per add: 2**22 → V_MAX → V_MAX → V_MAX - 2**22; then fire: - 4096
    assert v[0] == V_MAX - 2**22 - 4096 and s.all()
    # (saturating once at the end would give 3·2**22 - 2**22 = 2**23 → V_MAX: a different answer)


def test_output_equals_sum_when_far_from_limit():
    rng = np.random.default_rng(1)
    w = rng.integers(-3000, 3000, (64, 7)).astype(np.int64)
    s = rng.random(64) < 0.2
    acc0 = np.zeros(7, np.int64)
    acc, ops = F.output_step_fixed(acc0, s, w, np.full(7, V_MAX))
    assert np.array_equal(acc, w[s].sum(0)) and ops == 7 * int(s.sum())
    assert not acc0.any()                                   # caller's acc not modified


def test_output_clamps_per_joint_per_add():
    w = np.zeros((64, 7), np.int64)
    w[0], w[1] = 800, -300                                  # neuron 0 then neuron 1
    lim = np.array([500, 2000, 500, 500, 500, 500, 500], np.int64)
    s = np.zeros(64, bool)
    s[[0, 1]] = True
    acc, _ = F.output_step_fixed(np.zeros(7, np.int64), s, w, lim)
    # joint 0: 800 → clamp 500 → 200. joint 1 (limit 2000): 800 - 300 = 500
    assert acc[0] == 200 and acc[1] == 500


# ================================================================ model

def test_model_rejects_non_shift_beta():
    with pytest.raises(ValueError):
        F.SNNFixedModel(make_model(beta=0.9))


def test_acc_hold_expires_despite_spikes_and_rearms_after_quiet(monkeypatch):
    fm = F.SNNFixedModel(make_model(), acc_shift=2, acc_hold_ticks=2, acc_rearm_ticks=4)
    fm.w_in_q.fill(0)
    fm.w_in_q[0, 0] = 2**F.FMT["v"]["frac"]  # channel 0 fires neuron 0 once per event
    fm.w_out_q[0, :] = 4000
    reflex = F.SNNFixedReflex(fm)
    obs = random_obs(10)

    def replay():
        events = iter((1, 1, 0, 0, 0, 0, 1, 0, 0, 0))

        def encode(_):
            on = np.zeros(28, dtype=int)
            on[0] = next(events)
            return on, np.zeros_like(on)

        monkeypatch.setattr(reflex.enc, "step", encode)
        values = []
        for sample in obs:
            reflex.compute(sample)
            values.append(int(reflex.acc[0]))
        return values

    expected = [4000, 8000, 8000, 6000, 4500, 3375, 6532, 6532, 6532, 4899]
    assert replay() == expected
    reflex.reset()
    assert replay() == expected


def test_model_no_floor_is_plain_rounding():
    m = make_model()
    fm = F.SNNFixedModel(m)
    assert np.array_equal(fm.w_in_rom, np.round(m.w_in * 64).astype(np.int64))
    assert np.array_equal(fm.w_in_q, fm.w_in_rom << 6)
    assert np.array_equal(fm.w_out_q, np.round(m.w_out * 2**16).astype(np.int64))
    assert np.all(fm.acc_limit_q <= m.torque_limit / m.y_scale * 2**16)   # floor(): never above the float limit


def test_model_floor_folds_ratio_before_rounding():
    m = make_model()
    floor = np.zeros(28)
    floor[14] = 0.4                                         # channel 14: θ 0.1 → 0.4, ratio 4
    fm = F.SNNFixedModel(m, floor)
    for row in (14, 28 + 14):                               # its ON and OFF rows
        assert np.array_equal(fm.w_in_rom[row], np.round(m.w_in[row] * 4 * 64).astype(np.int64))
    assert np.array_equal(fm.w_in_rom[0], np.round(m.w_in[0] * 64).astype(np.int64))   # others untouched


def test_model_rejects_floor_too_big_for_w_in():
    floor = np.full(28, 0.1 * 10000)                        # ratio 10000 → |w| ~ 3000+, > Q9.6's ±512
    with pytest.raises(ValueError):
        F.SNNFixedModel(make_model(), floor)


# ================================================================ reflex

def reference_run(fm, obs_list):
    """Independent integer reference ('answer key'): matmul input, acc clamped once per tick.
    Matches SNNFixedReflex bit for bit as long as no clamp is hit mid-tick."""
    r = SNNReflex(fm.model)                                 # only for its features + encoder
    r.reset()
    v, acc = np.zeros(64, np.int64), np.zeros(7, np.int64)
    out = []
    for o in obs_list:
        on, off = r.enc.step(r.features.step(o))
        v = F.sat(F.leak_fixed(v) + np.concatenate([on, off]) @ fm.w_in_q, 24)
        v, s = F.fire_fixed(v)
        acc = np.clip(acc + fm.w_out_q[s].sum(0), -fm.acc_limit_q, fm.acc_limit_q)
        out.append((v.copy(), s.copy(), acc.copy()))
    return out


def test_reflex_matches_reference_bit_for_bit():
    # Limits high enough that acc never clamps: then per-add and per-tick clamping must agree exactly.
    # (With the real 12 N·m limits a joint can pin mid-tick, and the two legitimately differ.)
    fm = F.SNNFixedModel(make_model(limit=(100.,) * 7))
    obs = random_obs()
    r = F.SNNFixedReflex(fm)
    for o in obs:
        r.step(o)
    ref = reference_run(fm, obs)
    assert sum(s.sum() for _, s, _ in ref) > 0              # the test actually spikes
    for t, (v, s, acc) in enumerate(ref):
        assert np.array_equal(r.trace["v"][t], v), t
        assert np.array_equal(r.trace["spike"][t], s), t
        assert np.array_equal(r.trace["acc"][t], acc), t


def test_reflex_torque_is_dequantized_acc():
    fm = F.SNNFixedModel(make_model())
    r = F.SNNFixedReflex(fm)
    for o in random_obs():
        tau, _ = r.step(o)
    assert np.allclose(tau, r.acc / 2**16 * fm.model.y_scale)


def test_reflex_calm_is_silent():
    # Same obs every tick → no events → no ops, no spikes, zero torque (no bias)
    o = random_obs(T=1)[0]
    r = F.SNNFixedReflex(F.SNNFixedModel(make_model()))
    for _ in range(50):
        tau, _ = r.step(o)
    assert not np.any(tau) and sum(r.ops_lazy) == 0


def test_reflex_reset_repeats_episode():
    r = F.SNNFixedReflex(F.SNNFixedModel(make_model()))
    obs = random_obs()
    runs = []
    for _ in range(2):
        r.reset()
        runs.append(np.array([r.step(o)[0] for o in obs]))
    assert np.array_equal(runs[0], runs[1]) and len(r.trace["acc"]) == len(obs)


# ================================================================ export

def read_hex(path, bits):
    vals = [int(line, 16) for line in path.read_text().split()]
    return np.array([x - (1 << bits) if x >= 1 << (bits - 1) else x for x in vals], dtype=np.int64)


def test_export_roundtrip(tmp_path):
    fm = F.SNNFixedModel(make_model())
    r = F.SNNFixedReflex(fm)
    obs = random_obs()
    for o in obs:
        r.step(o)
    out = F.export_golden(r, tmp_path)
    T = len(obs)

    assert np.array_equal(read_hex(out / "w_in.hex", 16).reshape(56, 64), fm.w_in_rom)
    assert np.array_equal(read_hex(out / "w_out.hex", 16).reshape(64, 7), fm.w_out_q)
    assert np.array_equal(read_hex(out / "acc_limit.hex", 24), fm.acc_limit_q)
    counts = np.concatenate([np.array(r.trace["on"]), np.array(r.trace["off"])], axis=1)
    assert np.array_equal(read_hex(out / "events.hex", 8 + 1).reshape(T, 56), counts)  # counts ≥ 0: no sign
    assert np.array_equal(read_hex(out / "acc.hex", 24).reshape(T, 7), np.array(r.trace["acc"]))
    assert np.array_equal(read_hex(out / "v.hex", 24).reshape(T, 64), np.array(r.trace["v"]))
    masks = [int(x, 16) for x in (out / "spike.hex").read_text().split()]
    spikes = np.array([[(m >> i) & 1 for i in range(64)] for m in masks], dtype=bool)
    assert np.array_equal(spikes, np.array(r.trace["spike"]))
    assert f"N_TICKS   = {T};" in (out / "params.svh").read_text()
