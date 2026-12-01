# results/report: report and poster results

Written up in `yash_notes/RESULTS.md`. Tables: `tables.md`. Figures: `figures/` (PNG 200 dpi + PDF).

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
| `synth/ecp5_arm/` | synthesis with the arm SNN's ROMs |
