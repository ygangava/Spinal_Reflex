"""All report / poster figures and tables from saved results (no simulation here).

  python -m scripts.report_figures        → results/report/figures/*.png|pdf, results/report/tables.md

Inputs (produce them first):
  results/report/data/episodes.csv, episodes_dev.csv, traces.npz, event_hist.csv   python -m scripts.report_eval [dev]
  results/report/data/acc_leak.csv                                                  python -m scripts.report_acc_leak
  results/report/rtl/ticks_*.csv, tb_core_*.log, mutation.txt                       tb_core +csv=..., bug injection
  results/report/synth/*/pnr.log, */stat.txt                                        rtl/synth/synth.sh (+ variants)
  results/noise/noise_sweep.csv, results/mismatch/mismatch_sweep.csv                existing robustness sweeps
"""
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

R = Path("results/report")
FIG = R / "figures"
DATA = R / "data"
CTRL = ["OSC", "High-KP OSC", "Oracle", "Observer", "MLP", "Delta MLP", "SNN", "SNN fixed"]
COL = {"OSC": "#7f7f7f", "High-KP OSC": "#bcbd22", "Oracle": "#2ca02c", "Observer": "#ff7f0e",
       "MLP": "#1f77b4", "Delta MLP": "#17becf", "SNN": "#d62728", "SNN fixed": "#9467bd"}
KINDS = ["sustained", "impact", "press"]
FMAX_MHZ = None
LABEL = {"MLP": "Periodic MLP", "MLP arm": "Periodic MLP arm", "Delta MLP": "Delta MLP (event-driven)",
         "Delta MLP arm": "Delta MLP arm (event-driven)"}


def disp(c):
    return LABEL.get(c, c)      # filled from the synthesis log
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "savefig.bbox": "tight", "savefig.dpi": 200})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print("  ", name)


def read_csv(p):
    return list(csv.DictReader(open(p)))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def group_mean(rows, key, by=("kind", "controller")):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[b] for b in by)].append(num(r.get(key)))
    return {k: (np.nanmean(v) if np.isfinite(v).any() else np.nan) for k, v in g.items()}


def group_std(rows, key, by=("kind", "controller")):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[b] for b in by)].append(num(r.get(key)))
    return {k: np.nanstd(v) for k, v in g.items()}


# ---------------------------------------------------------------- 1. accuracy (test set)
def fig_accuracy(rows):
    metrics = [("peak_mm", "Peak hand error (mm)"), ("auc_mm_s", "Error area (mm·s)"), ("final_mm", "Final error, 1 s after push (mm)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (key, label) in zip(axes, metrics):
        m, s = group_mean(rows, key), group_std(rows, key)
        w = 0.1
        for i, c in enumerate(CTRL):
            x = np.arange(len(KINDS)) + (i - len(CTRL) / 2 + 0.5) * w
            ax.bar(x, [m[(k, c)] for k in KINDS], w, yerr=[s[(k, c)] for k in KINDS], color=COL[c], label=disp(c),
                   error_kw=dict(lw=0.6, alpha=0.5))
        ax.set_xticks(range(len(KINDS)), KINDS)
        ax.set_ylabel(label)
        if key == "auc_mm_s":
            ax.set_yscale("log")
    axes[0].legend(ncol=2, fontsize=8)
    fig.suptitle("Held-out test pushes (seeds 200, 201; 32 impact, 32 sustained, 56 press). Mean ± std", y=1.02)
    save(fig, "01_accuracy_test")


# ---------------------------------------------------------------- 2. dev vs test (generalization)
def fig_dev_vs_test(test, dev):
    cs = ["OSC", "MLP", "Delta MLP", "SNN fixed"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, label in [(axes[0], "peak_mm", "Peak error (mm)"), (axes[1], "final_mm", "Final error (mm)")]:
        mt, md = group_mean(test, key), group_mean(dev, key)
        x = np.arange(2 * len(cs))
        for j, kind in enumerate(["sustained", "impact"]):
            for i, c in enumerate(cs):
                xi = j * (len(cs) + 1) + i
                ax.bar(xi - 0.2, md[(kind, c)], 0.4, color=COL[c], alpha=0.45, label="validation (seed 100)" if (i, j) == (0, 0) else None)
                ax.bar(xi + 0.2, mt[(kind, c)], 0.4, color=COL[c], label="test (seeds 200, 201)" if (i, j) == (0, 0) else None)
        ticks = [j * (len(cs) + 1) + i for j in range(2) for i in range(len(cs))]
        short = {"OSC": "OSC", "MLP": "Per. MLP", "Delta MLP": "ΔMLP", "SNN fixed": "SNN"}
        ax.set_xticks(ticks, [short[c] for k in ["sustained", "impact"] for c in cs], fontsize=8)
        for j, kind in enumerate(["sustained", "impact"]):
            ax.text(j * (len(cs) + 1) + (len(cs) - 1) / 2, -0.12, kind, transform=ax.get_xaxis_transform(),
                    ha="center", fontsize=9, fontweight="bold")
        ax.set_ylabel(label)
    axes[0].legend(fontsize=8)
    fig.suptitle("Generalization: light bars = validation pushes the SNN was tuned on, dark = held-out test pushes", y=1.02)
    save(fig, "02_dev_vs_test")


# ---------------------------------------------------------------- 3. example traces
def fig_traces(z):
    picks = [("sustained0", "Sustained push (20 N, 150 ms)"), ("impact0", "Impact (3 N·s, 20 ms)"),
             ("impact7", "Impact (6 N·s, 80 ms)"), ("press0", "Slow press")]
    cs = ["OSC", "Oracle", "MLP", "Delta MLP", "SNN fixed"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
    for ax, (tag, title) in zip(axes.flat, picks):
        on, end = int(z[f"{tag}|OSC|onset"]), int(z[f"{tag}|OSC|end"])
        for c in cs:
            e = z[f"{tag}|{c}|error_mm"]
            t = (np.arange(len(e)) - on) / 1000
            ax.plot(t, e, color=COL[c], lw=1.4 if c == "SNN fixed" else 1.0, label=disp(c))
        ax.axvspan(0, (end - on) / 1000, color="k", alpha=0.07, lw=0)
        ax.set_xlim(-0.1, (end - on) / 1000 + 1.0)
        ax.set_title(title)
        ax.set_xlabel("time from push onset (s)")
        ax.set_ylabel("hand error (mm)")
        f = z[f"{tag}|OSC|force_n"]
        ax2 = ax.twinx()
        ax2.plot(t, f, color="k", lw=0.6, ls=":")
        ax2.set_ylabel("push force (N)", fontsize=8)
        ax2.grid(False)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Example test pushes (shaded = push active, dotted = force)", y=1.01)
    fig.tight_layout()
    save(fig, "03_traces")


# ---------------------------------------------------------------- 4. compute per tick
def fig_compute(z, rows):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    tag = "sustained0"
    on = int(z[f"{tag}|OSC|onset"])
    ax = axes[0]
    for c, lab in [("MLP", "periodic MLP (MACs)"), ("Observer", "momentum observer (MACs)"),
                   ("Delta MLP", "delta MLP (MACs)"), ("SNN fixed", "SNN (adds)")]:
        o = z[f"{tag}|{c}|ops"]
        t = (np.arange(len(o)) - on) / 1000
        ax.plot(t, np.maximum(o, 0.5), color=COL[c], lw=1.0, label=lab, drawstyle="steps-mid")
    ax.set_yscale("log")
    ax.set_ylim(0.5, 2e4)
    ax.set_xlim(-0.3, 1.2)
    ax.set_xlabel("time from push onset (s)")
    ax.set_ylabel("operations per 1 ms tick (0 drawn at 0.5)")
    ax.set_title("Work per tick, one sustained push")
    ax.legend(fontsize=8)
    ax = axes[1]
    cs = ["MLP", "Observer", "Delta MLP", "SNN fixed"]
    allk = [r for r in rows if r["kind"] in KINDS]
    windows = [("calm_ops", "calm"), ("push_ops", "during push"), ("after_ops", "600 ms after")]
    w = 0.25
    for j, (key, lab) in enumerate(windows):
        m = group_mean(allk, key, by=("controller",))
        vals = [m[(c,)] for c in cs]
        ax.bar(np.arange(len(cs)) + (j - 1) * w, [max(v, 0.05) for v in vals], w, label=lab,
               color=["#c7c7c7", "#555555", "#999999"][j])
        for i, v in enumerate(vals):
            if v < 0.05:
                ax.text(i + (j - 1) * w, 0.07, "0", ha="center", fontsize=8)
    ax.set_yscale("log")
    ax.set_xticks(range(len(cs)), ["MLP", "Observer", "Delta MLP", "SNN"])
    ax.set_ylabel("mean ops / tick (all test pushes)")
    ax.set_title("Average work by phase")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "04_compute")


# ---------------------------------------------------------------- 5. SNN internals (raster)
def fig_snn_internals(z, tag="sustained0", name="05_snn_internals"):
    from reflex_snn.snn import SNNModel
    m = SNNModel.load("models/snn.npz")
    on, end = int(z[f"{tag}|OSC|onset"]), int(z[f"{tag}|OSC|end"])
    a, b = on - 100, min(end + 700, len(z[f"{tag}|SNN fixed|error_mm"]))
    t = (np.arange(a, b) - on) / 1000
    ev = np.concatenate([z[f"{tag}|SNN fixed|on"], z[f"{tag}|SNN fixed|off"]], axis=1)[a:b]
    sp = z[f"{tag}|SNN fixed|spike"][a:b]
    acc = z[f"{tag}|SNN fixed|acc"][a:b] / 2**16 * m.y_scale
    teach = z[f"{tag}|SNN fixed|tau_teacher"][a:b]
    err = z[f"{tag}|SNN fixed|error_mm"][a:b]
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True, gridspec_kw={"height_ratios": [1.2, 1.2, 1.2, 0.8]})
    ti, ch = np.nonzero(ev)
    axes[0].scatter(t[ti], ch, s=np.clip(ev[ti, ch], 1, 20) * 2, c=np.where(ch < 28, "#1f77b4", "#d62728"), marker="|")
    axes[0].set_ylabel("input channel\n(ON blue, OFF red)")
    axes[0].set_ylim(-1, 56)
    ti, nn = np.nonzero(sp)
    axes[1].scatter(t[ti], nn, s=6, c="k", marker="|")
    axes[1].set_ylabel("hidden neuron\nspikes")
    axes[1].set_ylim(-1, 64)
    for j in range(7):
        axes[2].plot(t, acc[:, j], lw=1.2, color=plt.cm.tab10(j), label=f"j{j}")
        axes[2].plot(t, teach[:, j], lw=0.7, ls="--", color=plt.cm.tab10(j))
    axes[2].set_ylabel("reflex torque (N·m)\nsolid SNN, dashed −JᵀF")
    axes[2].legend(ncol=7, fontsize=7, loc="upper right")
    axes[3].plot(t, err, color=COL["SNN fixed"], label="SNN fixed")
    axes[3].plot(t, z[f"{tag}|OSC|error_mm"][a:b], color=COL["OSC"], label="OSC only")
    axes[3].set_ylabel("hand error (mm)")
    axes[3].set_xlabel("time from push onset (s)")
    axes[3].legend(fontsize=8)
    for ax in axes:
        ax.axvspan(0, (end - on) / 1000, color="k", alpha=0.06, lw=0)
    fig.suptitle(f"Inside the SNN during one test push ({tag}): events → spikes → torque", y=0.995)
    fig.tight_layout()
    save(fig, name)


# ---------------------------------------------------------------- 6. RTL latency
def fig_rtl_latency(fmax):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    T = read_csv(R / "rtl/ticks_clean.csv")
    clocks = np.array([int(r["clocks"]) for r in T])
    evs = np.array([int(r["events"]) for r in T])
    ax = axes[0]
    ax.plot(np.arange(len(clocks)) / 1000, clocks / fmax, color=COL["SNN fixed"], lw=0.8)
    ax.set_xlabel("time (s), golden clean episode")
    ax.set_ylabel(f"core busy time per tick (µs @ {fmax:.1f} MHz)")
    ax.set_title("RTL latency per tick (measured; calm ticks skipped)")
    ax.set_yscale("log")
    ax = axes[1]
    for name, mk in [("clean", "o"), ("dq0.001", "s"), ("directed", "^"), ("directed_skip", "v")]:
        T = read_csv(R / f"rtl/ticks_{name}.csv")
        e = np.array([int(r["events"]) for r in T]); c = np.array([int(r["clocks"]) for r in T])
        ax.scatter(e, c, s=10, marker=mk, label=name, alpha=0.6)
    x = np.linspace(0, 260, 400)
    ax.plot(x, 198 + 66 * x, "k--", lw=0.8, label="198 + 66·events (v not settled)")
    ax.plot(x, 133 + 66 * x, "k:", lw=0.8, label="133 + 66·events (v settled: LEAK skipped)")
    ax.scatter([0], [3], s=40, facecolors="none", edgecolors="k", label="3 clocks (settled, no events)")
    ax.set_yscale("symlog", linthresh=200)
    ax.set_xlabel("input events in the tick")
    ax.set_ylabel("clocks")
    ax.set_title("Cycle count: exact 3-case model")
    ax.legend(fontsize=8)
    ax = axes[2]
    hist = defaultdict(int)
    for r in read_csv(DATA / "episodes.csv"):
        if r["controller"] == "SNN fixed" and r.get("clock_hist"):
            for item in r["clock_hist"].split(";"):
                c, k = item.split(":")
                hist[int(c)] += int(k)
    e = np.array(sorted(hist)); n = np.array([hist[c] for c in e])
    us = e / fmax
    order = np.argsort(us)
    cdf = np.cumsum(n[order]) / n.sum()
    ax.semilogx(us[order], cdf, color=COL["SNN fixed"])
    ax.axvline(1000, color="r", ls="--", lw=0.8)
    ax.text(1000, 0.5, " 1 ms tick budget ", color="r", fontsize=8, ha="right", transform=ax.get_xaxis_transform())
    ax.set_xlabel("core busy time per tick (µs)")
    ax.set_ylabel("fraction of ticks")
    ax.set_title(f"All test episodes ({n.sum():,} ticks): {100 * n[e == 3].sum() / n.sum():.0f}% skipped, max {us.max():.0f} µs")
    fig.tight_layout()
    save(fig, "06_rtl_latency")


# ---------------------------------------------------------------- 7. synthesis
def parse_pnr(p):
    s = Path(p).read_text()
    get = lambda cell: int(re.findall(rf"{cell}:\s+(\d+)/", s)[-1]) if re.findall(rf"{cell}:\s+(\d+)/", s) else 0
    f = re.findall(r"Max frequency for clock 'clk': ([0-9.]+)", s)
    return dict(LUT=get("TRELLIS_COMB"), FF=get("TRELLIS_FF"), BRAM=get("DP16KD"), DSP=get("MULT18X18D"),
                LUTRAM=get("TRELLIS_RAMW"), Fmax=float(f[-1]) if f else np.nan)


def fig_synth():
    variants = [("first version\n(W_out 7 reads/clk)", R / "synth/ecp5_baseline_pre_rowrom_pnr.log"),
                ("W_out row ROM", R / "synth/ecp5_pre_skip/pnr.log"),
                ("current\n(+ calm-tick skip)", R / "synth/ecp5/pnr.log"),
                ("row ROM, no v reset\n(estimate)", R / "synth/ecp5_noreset/pnr.log"),
                ("current,\narm ROMs", R / "synth/ecp5_arm/pnr.log"),
                ("current + acc leak\n(arm ROMs)", R / "synth/ecp5_arm_leak8/pnr.log")]
    V = [(n, parse_pnr(p)) for n, p in variants if p.exists()]
    fig, axes = plt.subplots(1, 4, figsize=(21, 3.8))
    for ax, key, lab in [(axes[0], "LUT", "LUTs"), (axes[1], "FF", "flip-flops"), (axes[2], "DSP", "DSP multipliers"),
                         (axes[3], "Fmax", "Fmax (MHz)")]:
        vals = [v[key] for _, v in V]
        bars = ax.bar(range(len(V)), vals, color=["#bbbbbb", "#c5b0d5", COL["SNN fixed"], "#dddddd", COL["SNN fixed"], "#e7298a"][:len(V)])
        ax.set_xticks(range(len(V)), [n for n, _ in V], fontsize=7)
        ax.set_title(lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}" if key != "Fmax" else f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("SNN core on Lattice ECP5-25F (Yosys + nextpnr, out of context). All variants: 4 BRAM (W_in)", y=1.03)
    fig.tight_layout()
    save(fig, "07_synthesis")
    return V


# ---------------------------------------------------------------- 8. verification
def parse_cov(p):
    s = Path(p).read_text()
    out = {}
    for line in s.splitlines():
        m = re.match(r"\s+state (\w+)\s+(\d+) clocks", line)
        if m:
            out[f"state {m.group(1)}"] = int(m.group(2))
    pat = {"v saturation +": r"v saturation \+ / -\s+(\d+)", "v saturation −": r"v saturation \+ / -\s+\d+(?:\s+<-- HOLE)? / (\d+)",
           "acc clamp +": r"acc clamp \+ / -\s+(\d+)", "acc clamp −": r"acc clamp \+ / -\s+\d+(?:\s+<-- HOLE)? / (\d+)",
           "v exactly 4096": r"v exactly at threshold\s+(\d+)", "valid + eot together": r"ev_valid && eot together\s+(\d+)",
           "repeated channel": r"ticks with repeated ch\s+(\d+)", "back-to-back events": r"back-to-back events\s+(\d+)"}
    for k, rx in pat.items():
        m = re.search(rx, s)
        out[k] = int(m.group(1)) if m else 0
    m = re.search(r"events/tick\s+0:(\d+)\s+1:(\d+)\s+2-3:(\d+)\s+4-7:(\d+)\s+8\+:(\d+)", s)
    for lab, v in zip(["0 events", "1 event", "2-3 events", "4-7 events", "8+ events"], m.groups()):
        out[f"ticks: {lab}"] = int(v)
    return out


def fig_verification():
    logs = {"clean": R / "rtl/tb_core_clean_plain.log", "dq0.001": R / "rtl/tb_core_dq0.001_plain.log",
            "directed\n+eot_with_last": R / "rtl/tb_core_directed.log"}
    C = {k: parse_cov(p) for k, p in logs.items()}
    bins = [b for b in C["clean"] if not b.startswith("state")]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    M = np.array([[C[k][b] for k in logs] for b in bins], float)
    hit = M > 0
    ax.imshow(hit, cmap="Greens", vmin=-0.3, vmax=1.3, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{int(M[i, j]):,}" if M[i, j] else "HOLE", ha="center", va="center", fontsize=8,
                    color="k" if M[i, j] else "#b00000", fontweight="normal" if M[i, j] else "bold")
    ax.set_xticks(range(len(logs)), list(logs))
    ax.set_yticks(range(len(bins)), bins)
    ax.set_title("Functional coverage per test run (merged: no holes)")
    ax.grid(False)
    ax = axes[1]
    L = [l for l in (R / "rtl/mutation.txt").read_text().splitlines() if "CAUGHT" in l or "MISSED" in l]
    names = [l[:34].strip() for l in L]
    clean = [re.search(r"clean: (\S+)", l).group(1) != "pass" for l in L]
    direc = [re.search(r"directed: (\S+)", l).group(1) != "pass" for l in L]
    how = [re.search(r"directed: (\S+)", l).group(1) for l in L]
    Mm = np.array([clean, direc], float).T
    ax.imshow(Mm, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for i in range(len(L)):
        ax.text(0, i, "caught" if clean[i] else "missed", ha="center", va="center", fontsize=8)
        ax.text(1, i, how[i].replace("FAIL", "").strip("[]") or "caught", ha="center", va="center", fontsize=7)
    ax.set_xticks([0, 1], ["real episodes\n(clean replay)", "+ directed corners\n(+eot_with_last)"])
    ax.set_yticks(range(len(L)), names, fontsize=8)
    ax.set_title(f"Bug injection: {sum(clean)}/{len(L)} → {sum(c or d for c, d in zip(clean, direc))}/{len(L)} caught")
    ax.grid(False)
    fig.tight_layout()
    save(fig, "08_verification")
    return C


# ---------------------------------------------------------------- 9. fixed vs float
def fig_fixed_vs_float(rows):
    fl = {(r["seed"], r["kind"], r["push_id"]): r for r in rows if r["controller"] == "SNN"}
    fx = {(r["seed"], r["kind"], r["push_id"]): r for r in rows if r["controller"] == "SNN fixed"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, key, lab in [(axes[0], "peak_mm", "peak error (mm)"), (axes[1], "auc_mm_s", "error area (mm·s)")]:
        for kind, mk in zip(KINDS, "os^"):
            ks = [k for k in fl if k[1] == kind]
            ax.scatter([num(fl[k][key]) for k in ks], [num(fx[k][key]) for k in ks], s=14, marker=mk, label=kind, alpha=0.7)
        lim = ax.get_xlim()
        ax.plot(lim, lim, "k--", lw=0.7)
        ax.set_xlabel(f"float SNN {lab}")
        ax.set_ylabel(f"fixed-point SNN {lab}")
    axes[0].legend(fontsize=8)
    fig.suptitle("Fixed point (= the RTL, bit-exact) vs float, every test push: on the diagonal", y=1.02)
    fig.tight_layout()
    save(fig, "09_fixed_vs_float")


# ---------------------------------------------------------------- 10. acc leak experiment
def fig_acc_leak():
    rows = read_csv(DATA / "acc_leak.csv")
    shifts = ["none", "10", "8", "7", "6", "5"]
    lab = ["∞", "1024", "256", "128", "64", "32"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, key, yl in [(axes[0], "peak_mm", "peak (mm)"), (axes[1], "auc_mm_s", "error area (mm·s)"),
                        (axes[2], "final_mm", "final error (mm)")]:
        for kind, c in zip(KINDS, ["#1f77b4", "#d62728", "#2ca02c"]):
            m = [np.mean([num(r[key]) for r in rows if r["kind"] == kind and r["shift"] == s]) for s in shifts]
            ax.plot(range(len(shifts)), m, "o-", color=c, label=kind)
        ax.set_xticks(range(len(shifts)), lab)
        ax.set_xlabel("accumulator leak time constant (ms)")
        ax.set_ylabel(yl)
    axes[0].legend(fontsize=8)
    fig.suptitle("Experiment: leaky torque accumulators (acc −= acc >> s each tick), no retraining, test pushes", y=1.03)
    fig.tight_layout()
    save(fig, "10_acc_leak")


def fig_acc_leak_val():
    """10b: τ chosen on VALIDATION (seed 100, whole arm, arm SNN). Rule fixed before the run: weakest leak (largest τ)
    with mean final contact offset ≤ 1 mm. Returns T11 lines."""
    p = DATA / "acc_leak_arm_val.csv"
    if not p.exists():
        return []
    rows = read_csv(p)
    shifts = ["none", "10", "9", "8", "7", "6", "5"]
    lab = ["∞", "1024", "512", "256", "128", "64", "32"]
    m = lambda s, k, kind=None: np.mean([num(r[k]) for r in rows if r["shift"] == s and (kind is None or r["kind"] == kind)])
    fin = [m(s, "contact_final_mm") for s in shifts]
    pick = next(i for i in range(1, len(shifts)) if fin[i] <= 1.0)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    axes[0].plot(range(len(shifts)), fin, "o-", color="k", label="all pushes")
    axes[0].axhline(1.0, ls="--", color="gray", lw=1)
    axes[0].text(len(shifts) - 1, 1.08, "1 mm rule", ha="right", fontsize=8, color="gray")
    for ax, k, yl in [(axes[1], "contact_peak_mm", "peak contact displacement (mm)"),
                      (axes[2], "contact_final_mm", "final offset (mm)")]:
        for kind, c in zip(["sustained", "impact"], ["#d62728", "#1f77b4"]):
            ax.plot(range(len(shifts)), [m(s, k, kind) for s in shifts], "o-", color=c, label=kind)
        ax.set_ylabel(yl)
    axes[0].set_ylabel("mean final offset (mm)")
    for ax in axes:
        ax.set_xticks(range(len(shifts)), lab)
        ax.set_xlabel("acc leak time constant τ (ms)")
        ax.axvline(pick, color="#e7298a", lw=6, alpha=0.18)
        ax.legend(fontsize=8)
    fig.suptitle(f"Choosing the accumulator leak on VALIDATION pushes (seed 100, all 6 bodies): "
                 f"weakest leak with final offset ≤ 1 mm → τ = {lab[pick]} ms (shift {shifts[pick]})", y=1.03)
    fig.tight_layout()
    save(fig, "10b_acc_leak_val")
    L = ["\n## T11. Acc leak τ chosen on validation (seed 100, arm SNN, all bodies); rule: weakest leak with final ≤ 1 mm\n",
         "| τ (ms) | shift | final offset, all (mm) | sustained peak / final | impact peak / final | press hold (mm) |",
         "|---|---|---|---|---|---|"]
    for i, (s, l) in enumerate(zip(shifts, lab)):
        b = "**" if i == pick else ""
        L.append(f"| {b}{l}{b} | {s} | {b}{fin[i]:.2f}{b} | {m(s, 'contact_peak_mm', 'sustained'):.2f} / "
                 f"{m(s, 'contact_final_mm', 'sustained'):.2f} | {m(s, 'contact_peak_mm', 'impact'):.2f} / "
                 f"{m(s, 'contact_final_mm', 'impact'):.2f} | {m(s, 'hold_mm', 'press'):.2f} |")
    return L


# ---------------------------------------------------------------- 11. robustness (existing sweeps)
def fig_robustness():
    N = read_csv("results/noise/noise_sweep.csv")
    cs = ["OSC", "MLP", "Observer K=1000", "Delta MLP k=0.01 floor", "SNN floor", "SNN"]
    colors = {"OSC": COL["OSC"], "MLP": COL["MLP"], "Observer K=1000": COL["Observer"],
              "Delta MLP k=0.01 floor": COL["Delta MLP"], "SNN floor": COL["SNN fixed"], "SNN": COL["SNN"]}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, kind in zip(axes[:2], ["sustained", "impact"]):
        for c in cs:
            dq = sorted({num(r["dq_std"]) for r in N})
            m = [np.mean([num(r["peak_mm"]) for r in N if r["controller"] == c and r["kind"] == kind and num(r["dq_std"]) == d]) for d in dq]
            ax.plot([max(d, 3e-5) for d in dq], m, "o-", color=colors[c], label=disp(c), ls="--" if c == "SNN" else "-")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("joint-velocity noise σ (rad/s), 0 drawn at 3e-5")
        ax.set_ylabel("peak error (mm)")
        ax.set_title(f"Sensor noise: {kind} (validation pushes)")
    axes[0].legend(fontsize=7)
    Mm = read_csv("results/mismatch/mismatch_sweep.csv")
    conds = ["nominal", "payload 0.5 kg", "payload 1 kg", "payload 2 kg", "links x0.8", "links x1.2"]
    cs2 = sorted({r["controller"] for r in Mm})
    ax = axes[2]
    for c in cs2:
        m = [np.mean([num(r["calm_mm"]) for r in Mm if r["controller"] == c and r["condition"] == k]) for k in conds]
        ax.plot(range(len(conds)), m, "o-", label=disp(c), color=COL.get(c.split(" k=")[0].split(" K=")[0], None))
    ax.set_xticks(range(len(conds)), conds, rotation=30, fontsize=8)
    ax.set_ylabel("calm (gravity sag) error (mm)")
    ax.set_title("Model mismatch: error before any push")
    ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "11_robustness")


# ---------------------------------------------------------------- 12. architecture diagram
def box(ax, x, y, w, h, text, fc="#eeeeee", fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="k", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, x0, y0, x1, y1, text=""):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.12, text, ha="center", fontsize=7)


def fig_architecture():
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5), gridspec_kw={"height_ratios": [1, 1.35]})
    ax = axes[0]
    ax.set_xlim(0, 13); ax.set_ylim(0, 3); ax.axis("off")
    box(ax, 0.2, 1.0, 1.8, 1.0, "MuJoCo Panda\n(7 joints, 1 kHz)\n+ external push", "#dde8f5")
    box(ax, 2.6, 1.0, 1.9, 1.0, "28 features\n(pos err, vel,\naccel, Δtorque)", "#f5f5dd")
    box(ax, 5.1, 1.0, 1.9, 1.0, "send-on-delta\nencoder\n56 ON/OFF channels", "#f5f5dd")
    box(ax, 7.6, 0.8, 2.6, 1.4, "SNN core (FPGA)\n56 → 64 LIF → 7 acc\nadds only, event-driven", "#e6dcf0", 10)
    box(ax, 10.8, 1.0, 1.9, 1.0, "+ OSC torque\n(limits 87/12 N·m,\n1000 N·m/s)", "#dde8f5")
    arrow(ax, 2.0, 1.5, 2.6, 1.5, "q, dq, τ")
    arrow(ax, 4.5, 1.5, 5.1, 1.5)
    arrow(ax, 7.0, 1.5, 7.6, 1.5, "events")
    arrow(ax, 10.2, 1.5, 10.8, 1.5, "7 torques")
    ax.plot([11.75, 11.75, 1.1, 1.1], [1.0, 0.35, 0.35, 0.98], color="k", lw=1)
    ax.annotate("", (1.1, 1.0), (1.1, 0.6), arrowprops=dict(arrowstyle="->", lw=1))
    ax.text(6.5, 0.1, "applied torque → arm (closed loop, every 1 ms tick)", ha="center", fontsize=8)
    ax.text(4.8, 2.15, "host (Python)", fontsize=8, color="#666", ha="center")
    ax.text(8.9, 2.35, "FPGA", fontsize=8, color="#666", ha="center")
    ax.set_title("System: event-driven spiking reflex added to an operational-space controller", fontsize=11)

    ax = axes[1]
    ax.set_xlim(0, 13); ax.set_ylim(0, 4.6); ax.axis("off")
    box(ax, 0.2, 3.5, 2.4, 0.8, "FSM (Moore)\nIDLE→LEAK→WAIT⇄ADD\n→FIRE→OUT→DONE", "#fde5d0", 8)
    box(ax, 0.2, 2.2, 2.4, 0.9, "host interface\nstart, ev_valid/ev_ch/ev_ready\neot (valid/ready), done", "#eeeeee", 8)
    box(ax, 3.3, 3.4, 2.2, 0.9, "W_in ROM\n56×64 × 16 b (Q9.6)\n4 BRAM", "#dde8f5", 8)
    box(ax, 3.3, 2.1, 2.2, 0.9, "v RAM\n64 × 24 b (Q11.12)", "#dde8f5", 8)
    box(ax, 3.3, 0.8, 2.2, 0.9, "W_out row ROM\n64 × 112 b\n(7 joints / read)", "#dde8f5", 8)
    box(ax, 6.3, 2.0, 2.6, 2.3, "stage 2 datapath\nLEAK: v − ((v+8)>>>4)\nADD: sat(v + w<<6)\nFIRE: v≥4096 ? v−4096\nOUT: 7 × clamp(acc + w)", "#e6dcf0", 8)
    box(ax, 9.7, 3.0, 1.6, 0.9, "spike[63:0]", "#eeeeee", 8)
    box(ax, 9.7, 1.4, 1.6, 0.9, "acc ×7\n24 b (Q7.16)", "#eeeeee", 8)
    box(ax, 11.7, 1.4, 1.2, 0.9, "torque\nto host", "#dde8f5", 8)
    arrow(ax, 2.6, 3.9, 3.3, 3.9, "i, e")
    arrow(ax, 5.5, 3.85, 6.3, 3.5, "w")
    arrow(ax, 5.5, 2.55, 6.3, 2.8, "v[i]")
    arrow(ax, 5.5, 1.25, 6.3, 2.2, "row")
    arrow(ax, 8.9, 3.4, 9.7, 3.45)
    arrow(ax, 8.9, 2.3, 9.7, 1.85)
    arrow(ax, 11.3, 1.85, 11.7, 1.85)
    ax.annotate("", (5.5, 2.25), (6.3, 2.15), arrowprops=dict(arrowstyle="->", lw=1, ls="--", color="#9467bd"))
    ax.text(4.4, 1.9, "↑ write back v[i] (1 neuron / clock)", fontsize=7, ha="center", va="center", color="#9467bd")
    ax.text(6.5, 4.45, "stage 1: read at address i → stage 2: compute + write (2-stage pipeline, 65 clocks / pass)", ha="center", fontsize=8)
    ax.set_title("SNN core micro-architecture (event-major, time-multiplexed: one datapath for all 64 neurons)", fontsize=11)
    fig.tight_layout()
    save(fig, "00_architecture")


# ---------------------------------------------------------------- 12/13. whole arm (pushes on link3..link7 + hand)
BODIES = ["link3", "link4", "link5", "link6", "link7", "hand"]
ARM_COL = {"MLP arm": "#08306b", "Delta MLP arm": "#00676b", "SNN arm": "#67000d", "SNN fixed arm": "#3f007d",
           "SNN fixed arm + leak": "#e7298a"}


def arm_rows():
    rows = read_csv(DATA / "episodes_bodies.csv")
    if (DATA / "episodes_bodies_arm.csv").exists():
        rows += read_csv(DATA / "episodes_bodies_arm.csv")
    if (DATA / "acc_leak_arm.csv").exists():            # arm SNN + accumulator leak τ ≈ 256 ms (scripts.report_acc_leak arm)
        rows += [dict(r, controller="SNN fixed arm + leak") for r in read_csv(DATA / "acc_leak_arm.csv") if r["shift"] == "8"]
    return rows


def ctrl_list(rows):
    have = {r["controller"] for r in rows}
    return [c for c in ["OSC", "Oracle", "Observer", "MLP", "Delta MLP", "SNN fixed",
                        "MLP arm", "Delta MLP arm", "SNN fixed arm", "SNN fixed arm + leak"] if c in have]


def color(c):
    return ARM_COL.get(c, COL.get(c, "k"))


def fig_bodies(rows):
    cs = ctrl_list(rows)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True)
    for i, kind in enumerate(["sustained", "impact"]):
        for j, (key, lab) in enumerate([("contact_peak_mm", "peak contact-point displacement (mm)"),
                                        ("contact_final_mm", "final contact offset, 1 s after (mm)"),
                                        ("peak_mm", "peak HAND error (mm)")]):
            ax = axes[i, j]
            m = group_mean([r for r in rows if r["kind"] == kind], key, by=("body", "controller"))
            for c in cs:
                ax.plot(range(len(BODIES)), [m.get((b, c), np.nan) for b in BODIES], "o-" if " arm" not in c else "s--",
                        color=color(c), label=disp(c), lw=1.8 if c.startswith("SNN") else 1.1, ms=4)
            ax.set_xticks(range(len(BODIES)), BODIES)
            ax.set_title(f"{kind}: {lab}", fontsize=10)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=8, bbox_to_anchor=(0.5, -0.06), frameon=False)
    for ax in axes[1]:
        ax.set_xlabel("pushed body (base → hand)")
    fig.suptitle("Pushes on different links (test seeds 200/201; same forces/impulses on every body). "
                 "Solid = hand-trained models, dashed = arm-trained", y=1.01)
    fig.tight_layout()
    save(fig, "12_bodies")


def fig_arm_overall(rows):
    cs = ctrl_list(rows)
    metrics = [("contact_peak_mm", "peak contact-point\ndisplacement (mm)"), ("contact_auc_mm_s", "contact displacement\narea (mm·s)"),
               ("contact_final_mm", "final contact offset (mm)"), ("joint_peak_rad", "peak joint error |q−q0| (rad)")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(17, 4.2))
    for ax, (key, lab) in zip(axes, metrics):
        w = 0.8 / len(cs)
        for i, c in enumerate(cs):
            m = group_mean(rows, key, by=("kind", "controller"))
            x = np.arange(3) + (i - len(cs) / 2 + 0.5) * w
            ax.bar(x, [m.get((k, c), np.nan) for k in KINDS], w, color=color(c), label=disp(c),
                   hatch="//" if " arm" in c else None, edgecolor="white" if " arm" in c else None, lw=0)
        ax.set_xticks(range(3), KINDS)
        ax.set_title(lab, fontsize=10)
        if key == "contact_auc_mm_s":
            ax.set_yscale("log")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=8, bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.suptitle("Whole arm: every test push on every body (link3–link7 + hand), mean. Hatched = retrained on arm-wide pushes", y=1.03)
    fig.tight_layout()
    save(fig, "13_arm_overall")


def fig_arm_overall_simple(rows):
    """13b: same as 13 but only the final versions, plain names (poster). All on the whole arm (test pushes on
    link3–link7 + hand). Learned models = arm-trained; SNN = arm SNN with the output leak (τ 256 ms)."""
    cs = [("OSC", "OSC alone"), ("Oracle", "Oracle"), ("Observer", "Observer"), ("MLP arm", "Periodic MLP"),
          ("Delta MLP arm", "Delta MLP"), ("SNN fixed arm + leak", "SNN")]
    metrics = [("contact_peak_mm", "peak contact-point\ndisplacement (mm)"), ("contact_auc_mm_s", "contact displacement\narea (mm·s)"),
               ("contact_final_mm", "final contact offset (mm)"), ("joint_peak_rad", "peak joint error |q−q0| (rad)")]
    m = {k: group_mean(rows, k, by=("kind", "controller")) for k, _ in metrics}
    fig, axes = plt.subplots(1, len(metrics), figsize=(18, 4.6))
    w = 0.8 / len(cs)
    for ax, (key, lab) in zip(axes, metrics):
        for i, (c, name) in enumerate(cs):
            x = np.arange(3) + (i - len(cs) / 2 + 0.5) * w
            ax.bar(x, [m[key].get((k, c), np.nan) for k in KINDS], w, color=color(c), label=name, lw=0)
        ax.set_xticks(range(3), KINDS, fontsize=12)
        ax.set_title(lab, fontsize=13)
        if key == "contact_auc_mm_s":
            ax.set_yscale("log")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(cs), fontsize=12, bbox_to_anchor=(0.5, -0.1), frameon=False)
    fig.suptitle("Whole arm: every test push on every body (link3–link7 + hand), mean", y=1.03, fontsize=14)
    fig.tight_layout()
    save(fig, "13b_arm_overall_simple")


def arm_tables(rows):
    cs = ctrl_list(rows)
    L = ["\n## T7. Whole arm (test pushes on link3–link7 + hand), mean over all bodies\n",
         "| Controller | Sust. contact peak (mm) | Sust. contact final (mm) | Impact contact peak (mm) | Impact contact AUC (mm·s) | "
         "Impact contact final (mm) | Press contact hold-peak (mm) | Push ops/tick |", "|---|---|---|---|---|---|---|---|"]
    pk, au, fi, po = (group_mean(rows, k) for k in ("contact_peak_mm", "contact_auc_mm_s", "contact_final_mm", "push_ops"))
    for c in cs:
        allpo = np.nanmean([num(r["push_ops"]) for r in rows if r["controller"] == c])
        f2 = lambda v: "—" if not np.isfinite(v) else f"{v:.2f}"
        L.append(f"| {disp(c)} | {f2(pk[('sustained', c)])} | {f2(fi[('sustained', c)])} | {f2(pk[('impact', c)])} | "
                 f"{f2(au[('impact', c)])} | {f2(fi[('impact', c)])} | {f2(pk[('press', c)])} | {allpo:.0f} |")
    L += ["\n## T8. Sustained pushes per body: peak contact-point displacement (mm) / final offset (mm)\n",
          "| Controller | " + " | ".join(BODIES) + " |", "|---|" + "---|" * len(BODIES)]
    sub = [r for r in rows if r["kind"] == "sustained"]
    pk, fi = group_mean(sub, "contact_peak_mm", by=("body", "controller")), group_mean(sub, "contact_final_mm", by=("body", "controller"))
    for c in cs:
        L.append(f"| {disp(c)} | " + " | ".join(f"{pk[(b, c)]:.1f} / {fi[(b, c)]:.1f}" for b in BODIES) + " |")
    L += ["\n## T9. Impacts per body: peak contact-point displacement (mm) / final offset (mm)\n",
          "| Controller | " + " | ".join(BODIES) + " |", "|---|" + "---|" * len(BODIES)]
    sub = [r for r in rows if r["kind"] == "impact"]
    pk, fi = group_mean(sub, "contact_peak_mm", by=("body", "controller")), group_mean(sub, "contact_final_mm", by=("body", "controller"))
    for c in cs:
        L.append(f"| {disp(c)} | " + " | ".join(f"{pk[(b, c)]:.1f} / {fi[(b, c)]:.1f}" for b in BODIES) + " |")
    with open(R / "tables.md", "a") as f:
        f.write("\n".join(L) + "\n")
    print("   tables.md (+ T7–T9)")


# ---------------------------------------------------------------- 14. accuracy vs energy (whole arm)
MAC_COST, MAC_COST_HI = 10, 32     # energy of one MAC in units of one add (Horowitz ISSCC'14, 45 nm: 32-bit mult 3.1 pJ, add 0.1 pJ)
SNN_EAGER = 128                    # per tick the core also leaks 64 v (shift+sub) and compares 64 v to threshold


def energy_points():
    """[(series, label, add_ops/tick, mac_ops/tick, rows)] averaged over every whole-arm test episode."""
    rows = read_csv(DATA / "episodes_bodies.csv") + read_csv(DATA / "episodes_bodies_arm.csv")
    if (DATA / "episodes_energy.csv").exists():
        rows += read_csv(DATA / "episodes_energy.csv")
    by = defaultdict(list)
    for r in rows:
        by[r["controller"]].append(r)
    leak = [r for r in read_csv(DATA / "acc_leak_arm.csv") if r["shift"] == "8"] if (DATA / "acc_leak_arm.csv").exists() else []
    avg = lambda rr: sum(num(r["total_ops"]) for r in rr) / sum(num(r["ticks"]) for r in rr)
    P = []
    for h in [1, 2, 4, 8, 16]:
        if f"MLP arm h{h}" in by:
            P.append(("Periodic MLP (hidden 1–64)", f"h={h}", 0, 35 * h, by[f"MLP arm h{h}"]))
    P.append(("Periodic MLP (hidden 1–64)", "h=64", 0, 2240, by["MLP arm"]))
    for k in [3.0, 2.0, 1.5, 1.0, 0.3]:
        if f"Delta MLP arm k{k:g}" in by:
            P.append(("Delta MLP (threshold k)", f"k={k:g}", 0, avg(by[f"Delta MLP arm k{k:g}"]), by[f"Delta MLP arm k{k:g}"]))
    P.append(("Delta MLP (threshold k)", "k=0.1", 0, avg(by["Delta MLP arm"]), by["Delta MLP arm"]))
    snn = by["SNN fixed arm"]
    tw = lambda rr, k: sum(num(r[k]) * num(r["ticks"]) for r in rr) / sum(num(r["ticks"]) for r in rr)
    P.append(("SNN (LIF), core before calm skip", "", tw(snn, "rtl_ops_noskip_mean"), 0, snn))
    P.append(("SNN (LIF), current core (calm skip)", "", tw(snn, "rtl_ops_mean"), 0, snn))
    P.append(("SNN (LIF), events + spikes only (ideal)", "", avg(snn), 0, snn))
    if leak and "rtl_ops_mean" in leak[0]:
        P.append(("SNN + output leak, current core", "", tw(leak, "rtl_ops_mean"), 0, leak))
        P.append(("SNN + output leak, ideal", "", avg(leak) + 7, 0, leak))
    P.append(("Momentum observer (+ M(q), b from OSC)", "", 0, 112, by["Observer"]))
    return P, by["OSC"]


def fig_energy():
    P, osc = energy_points()
    style = {"Periodic MLP (hidden 1–64)": (COL["MLP"], "o", "-"), "Delta MLP (threshold k)": (COL["Delta MLP"], "s", "-"),
             "SNN (LIF), core before calm skip": ("#c5b0d5", "D", ""), "SNN (LIF), current core (calm skip)": (COL["SNN fixed"], "D", ""),
             "SNN (LIF), events + spikes only (ideal)": (COL["SNN fixed"], "d", ""),
             "SNN + output leak, current core": ("#e7298a", "P", ""), "SNN + output leak, ideal": ("#e7298a", "p", ""),
             "Momentum observer (+ M(q), b from OSC)": (COL["Observer"], "^", "")}
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, kind, key, yl in [(axes[0], "sustained", "contact_peak_mm", "sustained pushes: peak displacement (mm)"),
                              (axes[1], "impact", "contact_peak_mm", "impacts: peak displacement (mm)"),
                              (axes[2], None, "contact_final_mm", "all pushes: final offset (mm)")]:
        sel = lambda rr: [num(r[key]) for r in rr if kind is None or r["kind"] == kind]
        series = defaultdict(list)
        for name, lab_, adds, macs, rr in P:
            e = adds + MAC_COST * macs
            e_hi = adds + MAC_COST_HI * macs
            y = np.mean(sel(rr))
            series[name].append((e, y))
            c, mk, ls = style[name]
            ax.errorbar(e, y, xerr=[[0], [e_hi - e]] if macs else None, fmt=mk, color=c, ms=7, capsize=2, lw=0.8,
                        label=name if len(series[name]) == 1 else None)
            if lab_:
                ax.annotate(lab_, (e, y), textcoords="offset points", xytext=(4, 4), fontsize=7, color=c)
        for name, pts in series.items():
            if style[name][2]:
                pts = sorted(pts)
                ax.plot([p[0] for p in pts], [p[1] for p in pts], style[name][2], color=style[name][0], lw=1, alpha=0.7)
        yo = np.mean(sel(osc))
        ax.axhline(yo, color=COL["OSC"], ls="--", lw=1)
        ax.text(3.5e4, yo, "OSC alone (no reflex) ", va="bottom", ha="right", fontsize=8, color=COL["OSC"])
        ax.axvspan(1, 40, color="#e7298a", alpha=0.06, lw=0)
        if kind == "sustained":
            ax.text(1.3, 0.5, "≤ 40 add-eq / tick: only the SNN\n(events-only cost = mostly idle use)\nbeats OSC", fontsize=8, color="#b0105f")
        ax.set_xscale("log")
        ax.set_xlim(1, 4e4)
        ax.set_xlabel(f"arithmetic energy per 1 ms tick (add-equivalents; 1 MAC = {MAC_COST} adds, bar → {MAC_COST_HI})")
        ax.set_ylabel(yl)
        sec = ax.secondary_xaxis("top", functions=(lambda x: x * 0.1, lambda x: x / 0.1))
        sec.set_xlabel("≈ pJ per tick (45 nm, 0.1 pJ / add)", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.1), frameon=False)
    fig.suptitle("Accuracy vs arithmetic energy, whole arm (test pushes on link3–link7 + hand), all models arm-trained. "
                 "Lower-left is better", y=1.04)
    fig.tight_layout()
    save(fig, "14_accuracy_vs_energy")
    # table
    L = ["\n## T10. Accuracy vs arithmetic energy (whole arm; energy in add-equivalents per tick, MAC = 10 adds)\n",
         "| Model | adds/tick | MACs/tick | energy (add-eq.) | sust. peak (mm) | impact peak (mm) | final offset (mm) |",
         "|---|---|---|---|---|---|---|"]
    for name, lab_, adds, macs, rr in P:
        m = lambda key, kind=None: np.mean([num(r[key]) for r in rr if kind is None or r["kind"] == kind])
        L.append(f"| {name} {lab_} | {adds:.1f} | {macs:.1f} | {adds + MAC_COST * macs:.0f} | {m('contact_peak_mm', 'sustained'):.2f} | "
                 f"{m('contact_peak_mm', 'impact'):.2f} | {m('contact_final_mm'):.2f} |")
    m = lambda key, kind=None: np.mean([num(r[key]) for r in osc if kind is None or r["kind"] == kind])
    L.append(f"| OSC alone | 0 | 0 | 0 | {m('contact_peak_mm', 'sustained'):.2f} | {m('contact_peak_mm', 'impact'):.2f} | {m('contact_final_mm'):.2f} |")
    with open(R / "tables.md", "a") as f:
        f.write("\n".join(L) + "\n")
    print("   tables.md (+ T10)")


# ---------------------------------------------------------------- tables
def tables(test, dev, V, C, fmax):
    L = ["# Report tables (generated by `python -m scripts.report_figures`)\n"]
    L.append("## T1. Accuracy on held-out test pushes (seeds 200, 201), mean over pushes\n")
    L.append("| Controller | Sustained peak (mm) | Sustained final (mm) | Impact peak (mm) | Impact AUC (mm·s) | Impact final (mm) | Press hold (mm) |")
    L.append("|---|---|---|---|---|---|---|")
    pk, au, fi, ho = (group_mean(test, k) for k in ("peak_mm", "auc_mm_s", "final_mm", "hold_mm"))
    for c in CTRL:
        L.append(f"| {disp(c)} | {pk[('sustained', c)]:.2f} | {fi[('sustained', c)]:.2f} | {pk[('impact', c)]:.2f} | "
                 f"{au[('impact', c)]:.2f} | {fi[('impact', c)]:.2f} | {ho[('press', c)]:.2f} |")
    L.append("\nPress hold = mean error while a slow press is held (low = resists, high = yields like OSC).\n")
    L.append("## T2. Validation (seed 100, the pushes the SNN was tuned on) vs test\n")
    L.append("| Controller | Sust. peak val → test | Sust. final val → test | Impact peak val → test | Impact final val → test |")
    L.append("|---|---|---|---|---|")
    pd_, fd = group_mean(dev, "peak_mm"), group_mean(dev, "final_mm")
    for c in ["OSC", "MLP", "Delta MLP", "SNN", "SNN fixed"]:
        L.append(f"| {disp(c)} | {pd_[('sustained', c)]:.2f} → {pk[('sustained', c)]:.2f} | {fd[('sustained', c)]:.2f} → {fi[('sustained', c)]:.2f} | "
                 f"{pd_[('impact', c)]:.2f} → {pk[('impact', c)]:.2f} | {fd[('impact', c)]:.2f} → {fi[('impact', c)]:.2f} |")
    L.append("\n## T3. Compute per 1 ms tick (test pushes, all kinds)\n")
    L.append("| Controller | Unit | Calm | During push | 600 ms after | Multipliers |")
    L.append("|---|---|---|---|---|---|")
    allk = [r for r in test if r["kind"] in KINDS]
    cm, pm, am = (group_mean(allk, k, by=("controller",)) for k in ("calm_ops", "push_ops", "after_ops"))
    unit = {"MLP": ("MAC", "yes (2,240/tick)"), "Observer": ("MAC", "yes (~112/tick) + M(q)"),
            "Delta MLP": ("MAC", "yes (on events)"), "SNN fixed": ("add", "none")}
    for c in ["MLP", "Observer", "Delta MLP", "SNN fixed"]:
        L.append(f"| {disp(c)} | {unit[c][0]} | {cm[(c,)]:.1f} | {pm[(c,)]:.1f} | {am[(c,)]:.1f} | {unit[c][1]} |")
    for kind in KINDS:
        sub = [r for r in test if r["kind"] == kind]
        p = group_mean(sub, "push_ops", by=("controller",))
        L.append(f"| SNN fixed, {kind} only | add | 0 | {p[('SNN fixed',)]:.1f} | | |")
    snn = [r for r in test if r["controller"] == "SNN fixed"]
    L.append("\n## T4. SNN core in hardware\n")
    L.append("| Quantity | Value |")
    L.append("|---|---|")
    L.append(f"| Clocks per tick | exactly: 3 if v settled and no events; 133 + 66·events if settled; else 198 + 66·events (validated every tick) |")
    L.append(f"| Fmax (ECP5-25F, nextpnr) | {fmax:.1f} MHz |")
    L.append(f"| Latency, skipped calm tick / unsettled tick | {3 / fmax * 1000:.0f} ns / {198 / fmax:.2f} µs |")
    L.append(f"| Mean clocks per tick, test episodes (before → with calm skip) | "
             f"{np.mean([num(r['rtl_clocks_mean_noskip']) for r in snn]):.0f} → {np.mean([num(r['rtl_clocks_mean']) for r in snn]):.0f} |")
    L.append(f"| Ticks fully skipped (test episodes) | {100 * np.mean([num(r['skip_frac']) for r in snn]):.0f} % |")
    mx = max(int(r["rtl_clocks_max"]) for r in snn)
    L.append(f"| Latency, worst tick over all test episodes | {mx / fmax:.1f} µs ({mx} clocks) of 1000 µs |")
    L.append(f"| Mean busy fraction of the 1 ms tick | {np.mean([num(r['rtl_clocks_mean']) for r in snn]) / fmax / 10:.2f} % |")
    L.append(f"| Ticks with ≥ 1 event (test) | {100 * np.mean([num(r['event_ticks_frac']) for r in snn]):.1f} % |")
    L.append(f"| Mean events / spikes per test episode | {np.mean([num(r['events']) for r in snn]):.0f} / {np.mean([num(r['spikes']) for r in snn]):.0f} |")
    L.append("\n## T5. Synthesis (ECP5-25F, out of context)\n")
    L.append("| Variant | LUT | FF | BRAM | DSP | LUTRAM | Fmax (MHz) |")
    L.append("|---|---|---|---|---|---|---|")
    for n, v in V:
        L.append(f"| {n.replace(chr(10), ' ')} | {v['LUT']} | {v['FF']} | {v['BRAM']} | {v['DSP']} | {v['LUTRAM']} | {v['Fmax']:.1f} |")
    L.append("\nOther targets (synthesis only, current core): see `synth/ice40/stat.txt`, `synth/xc7/stat.txt` and RESULTS.md.\n")
    L.append("## T6. Verification\n")
    L.append("| Run | Ticks | Result |")
    L.append("|---|---|---|")
    for sub, names in [("rtl", ["clean", "dq0.001", "directed", "directed_skip", "directed_leak8"]),
                       ("rtl_arm", ["link5_clean", "hand_clean", "link5_dq0.001",
                                    "link5_clean_leak8", "hand_clean_leak8", "link5_dq0.001_leak8"])]:
        for name in names:
            for log in [R / f"{sub}/tb_core_{name}_plain.log", R / f"{sub}/tb_core_{name}.log"]:
                if not log.exists():
                    continue
                s = log.read_text()
                m = re.search(r"^(PASS|FAIL).*$", s, re.M)
                arm = "arm " if sub == "rtl_arm" else ""
                L.append(f"| {arm}{name}{' +eot_with_last' if not log.name.endswith('_plain.log') else ''} | | {m.group(0) if m else '?'} |")
    L.append(f"| tb_pkg | | {(R / 'rtl/tb_pkg.log').read_text().splitlines()[0]} |")
    (R / "tables.md").write_text("\n".join(L) + "\n")
    print("   tables.md")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    test = read_csv(DATA / "episodes.csv")
    dev = read_csv(DATA / "episodes_dev.csv")
    z = np.load(DATA / "traces.npz")
    fmax = parse_pnr(R / "synth/ecp5/pnr.log")["Fmax"]
    print("figures:")
    fig_architecture()
    fig_accuracy(test)
    fig_dev_vs_test(test, dev)
    fig_traces(z)
    fig_compute(z, test)
    fig_snn_internals(z, "sustained0", "05_snn_internals")
    fig_snn_internals(z, "impact7", "05b_snn_internals_impact")
    fig_snn_internals(z, "impact0", "05c_snn_internals_impact_drift")     # the failure case: arm drifts after the push
    fig_rtl_latency(fmax)
    V = fig_synth()
    C = fig_verification()
    fig_fixed_vs_float(test)
    fig_acc_leak()
    fig_robustness()
    tables(test, dev, V, C, fmax)
    if (DATA / "episodes_bodies.csv").exists():
        rows = arm_rows()
        fig_bodies(rows)
        fig_arm_overall(rows)
        fig_arm_overall_simple(rows)
        arm_tables(rows)
    if (DATA / "episodes_bodies_arm.csv").exists():
        fig_energy()
    T11 = fig_acc_leak_val()
    if T11:
        with open(R / "tables.md", "a") as f:
            f.write("\n".join(T11) + "\n")
        print("   tables.md (+ T11)")


if __name__ == "__main__":
    main()
