# Spike-triggered output hold

The fixed-point SNN can now pause output leakage briefly after the first output
spike following 512 quiet ticks. The hold begins on the next tick and expires
after a fixed interval. Later spikes leave that expiration time alone. When
the hold expires, `acc -= acc >> 7` resumes, with a nominal time constant of
128 ms at 1 kHz. The rule uses the SNN's spikes and two counters.

## Validation

We compared the same arm-trained weights and 528 seed-100 cases per setting
at the fixed home target. Each disturbance was applied to link3 through link7
and the hand. The cases include 216 sustained pushes, 144 impacts, and 168
presses. Peak displacement is measured at the pushed body's center of mass
from onset through one second after release. Final displacement is measured
at the end of that window. The rerun reproduced all 528 existing baseline
rows for the constant 256 ms leak.

| Setting | Sustained peak (mm) | Impact peak (mm) | Mean final (mm) | 95th-percentile final (mm) | Cases with final > 1 mm |
|---|---:|---:|---:|---:|---:|
| Constant leak, nominal τ=256 ms | 7.907 | 14.912 | 0.458 | 1.513 | 62/528 |
| 192 ms hold, then nominal τ=128 ms | 4.132 | 14.429 | 0.105 | 0.418 | 3/528 |
| 256 ms hold, then nominal τ=128 ms | 3.297 | 14.623 | 0.139 | 0.552 | 8/528 |

The 192 ms hold is the better choice when recovery across disturbance types
matters. It lowered mean sustained peak displacement by 47.7%, with
improvements in all six per-body means. At the episode level, 189 of 216
sustained cases improved, 15 tied, and 12 got worse. The 256 ms hold gave
the lowest mean sustained peak among the evaluated settings.

The hold duration was explored and compared on seed 100. These are
validation results for a fixed-point software experiment. Test seeds
200 and 201 and the RTL hold implementation remain to be evaluated.

## Reproduce

From the repository root with the normal MuJoCo environment and Menagerie
revision `cda5236f98383f6fbaa4820c6b18dba892cd087f`:

```sh
python -m scripts.report_acc_leak hold-val --workers 8
```

The command writes the paired per-episode results to `runs/acc_hold_arm_val.csv`.
The 192-tick setting uses `SNNFixedModel(model, acc_shift=7, acc_hold_ticks=192)`.
