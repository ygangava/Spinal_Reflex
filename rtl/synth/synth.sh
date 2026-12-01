#!/usr/bin/env bash
# Synthesis + place-and-route of snn_core on a Lattice ECP5-25F (out of context: core only, no I/O pins).
# Needs oss-cad-suite (Yosys + slang + nextpnr), default location ~/tools/oss-cad-suite (override with OSS_CAD=...).
#
# Run from the repo root:
#   bash rtl/synth/synth.sh                       # ROMs + params.svh from runs/golden/clean
#   bash rtl/synth/synth.sh runs/golden/dq0.001   # another episode's ROMs (weights change the ROM contents, not the size)
#   bash rtl/synth/synth.sh runs/golden_arm/link5_clean_leak8   # arm ROMs + acc leak (params.svh ACC_SHIFT = 8)
#
# Outputs (rtl/synth/out/, gitignored):
#   yosys.log        full synthesis log
#   stat.txt         cell counts after synthesis (LUT4, FF, BRAM, DSP, ...)
#   snn_core.json    mapped netlist (input to place-and-route)
#   pnr.log          place-and-route log: utilisation, critical path, Fmax
#   report.json      machine-readable timing + utilisation
set -euo pipefail

OSS="${OSS_CAD:-$HOME/tools/oss-cad-suite}"
export PATH="$OSS/bin:$PATH"
G="${1:-runs/golden/clean}"
OUT=rtl/synth/out
mkdir -p "$OUT"

# 1. Synthesis: SV → ECP5 cells. -I finds params.svh, MEM_DIR points $readmemh at the ROM files.
yosys -m slang -q -l "$OUT/yosys.log" -p "
    read_slang -I $G -G MEM_DIR=\"$G/\" rtl/rtl_snn/snn_pkg.sv rtl/rtl_snn/snn_core.sv --top snn_core;
    synth_ecp5 -top snn_core -json $OUT/snn_core.json;
    tee -q -o $OUT/stat.txt stat"

# 2. Place and route + static timing. --freq is only a target; --timing-allow-fail so a miss doesn't stop the script.
nextpnr-ecp5 --25k --package CABGA381 --out-of-context --freq 100 --timing-allow-fail \
    --json "$OUT/snn_core.json" --log "$OUT/pnr.log" --report "$OUT/report.json" -q

# 3. Summary
fmax=$(grep -oE "Max frequency for clock 'clk': [0-9.]+" "$OUT/pnr.log" | tail -1 | grep -oE "[0-9.]+$")
echo "snn_core on LFE5U-25F (out of context), ROMs from $G"
grep -E "DP16KD:|MULT18X18D:|TRELLIS_FF:|TRELLIS_COMB:|TRELLIS_RAMW:" "$OUT/pnr.log" | sed 's/^Info: *//'
echo "Fmax: $fmax MHz"
# clocks/tick (exact, tb_core): settled calm tick 3; otherwise 198 + 66·events (133 + 66·events if v settled)
awk -v f="$fmax" 'BEGIN { printf "Latency: skipped calm tick (3 clk) %.3f us, unsettled tick (198 clk) %.2f us, worst real tick (792 clk) %.2f us, of a 1000 us tick\n", 3/f, 198/f, 792/f }'
echo "Critical path (source lines):"
awk '/Critical path report for clock/ {f=1} f && /Defined in/ {getline; print}' "$OUT/pnr.log" \
    | grep -oE "snn_(core|pkg)\.sv:[0-9]+" | uniq | sed 's/^/  /'
