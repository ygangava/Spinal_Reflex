# results/report: report and poster results

Tables: `tables.md`. Figures: `figures/` (PNG 200 dpi + PDF).

Regenerate (from the repo root):
```
venv/bin/python -m scripts.report_eval          # data/episodes.csv, traces.npz, event_hist.csv (test, seeds 200/201)
venv/bin/python -m scripts.report_eval dev      # data/episodes_dev.csv (validation, seed 100)
venv/bin/python -m scripts.report_acc_leak      # data/acc_leak.csv
bash rtl/synth/synth.sh                         # synthesis + place-and-route (copy rtl/synth/out → synth/ecp5)
vvp rtl/build/tb_core_<ep>.vvp +eot_with_last +csv=results/report/rtl/ticks_<ep>.csv > results/report/rtl/tb_core_<ep>.log
venv/bin/python -m scripts.report_figures       # figures/ + tables.md (no simulation)
```

| Folder | Contents |
|---|---|
| `figures/` | 00 architecture, 01 accuracy, 02 val vs test, 03 traces, 04 compute, 05/05b/05c SNN rasters, 06 RTL latency, 07 synthesis, 08 verification, 09 fixed vs float, 10 acc-leak experiment, 11 robustness |
| `data/` | per-episode CSVs (test 976 rows, validation 704, acc leak 720), example traces, event histogram |
| `rtl/` | tb_pkg / tb_core logs (plain and `+eot_with_last`), per-tick CSVs, bug-injection results |
| `synth/` | ECP5 (current, no-reset variant, first version), iCE40 UP5K and Artix-7 synthesis stats |

Whole arm (pushes on link3–link7 + hand), added later:
| File | Contents |
|---|---|
| `data/episodes_bodies.csv`, `episodes_bodies_arm.csv` | hand-trained (4,320 rows) and arm-trained (2,880 rows) models on every body |
| `data/acc_leak_arm.csv` | arm SNN with/without the accumulator leak, every body |
| `figures/12_bodies`, `13_arm_overall` | per-link and whole-arm figures; tables T7–T9 in `tables.md` |
| `rtl_arm/` | tb_core logs + per-tick CSVs on the arm SNN's golden vectors (`runs/golden_arm/`) |
| `synth/ecp5_arm/` | synthesis with the arm SNN's ROMs, current core (old core: `synth/ecp5_arm_pre_skip/`) |
| `synth/ecp5_arm_leak8/` | same, with the accumulator leak (ACC_SHIFT 8) |
| `rtl_arm/*_leak8*`, `rtl/*directed_leak8*`, `rtl/mutation_acc_leak.txt` | acc leak: bit-exact regression, directed clamp test, leak bug injection |
| `data/acc_leak_arm_val.csv`, `figures/10b_acc_leak_val.*` | τ chosen on validation pushes (table T11) |
| `data/acc_hold_arm_test.csv` | Paired seed-200/201 comparison of the constant leak and the 192 ms spike-triggered hold. Run `python -m scripts.report_acc_leak hold-test`. See [the experiment notes](../../docs/SNN_OUTPUT_LEAK.md). |

| `rtl/tb_core_directed_skip*.log`, `rtl/mutation_calm_skip.txt`, `rtl/pre_skip/` | calm-tick skip: new directed test, skip-logic bug injection, logs of the core before the skip |
| `synth/ecp5_pre_skip/` | synthesis before the calm-tick skip (`synth/ecp5/` = current core) |
| `data/episodes_energy.csv` | small periodic MLPs + delta MLP k sweep for figure 14 |
