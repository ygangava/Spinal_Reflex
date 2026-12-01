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

## Held-out test

The hold duration was selected on seed 100 and locked at 192 ms for the
seed-200/201 comparison. Both settings use the same weights and run the same
720 cases at the fixed home target, with 192 sustained pushes, 192 impacts,
and 336 presses across six contact locations. The hold was evaluated in the
fixed-point closed-loop software model. FPGA timing for it remains unmeasured.

| Contact-point metric | Constant leak, nominal τ=256 ms | 192 ms hold, then nominal τ=128 ms |
|---|---:|---:|
| Mean sustained peak (mm) | 10.424 | 7.129 |
| Mean sustained final (mm) | 0.376 | 0.060 |
| Mean impact peak (mm) | 14.171 | 14.436 |
| Mean impact final (mm) | 0.586 | 0.211 |
| Mean final across all cases (mm) | 0.436 | 0.139 |
| 95th-percentile final across all cases (mm) | 1.334 | 0.516 |
| Final displacement > 1 mm | 82/720 | 10/720 |

Sustained peak displacement fell by 31.6% and improved in all 192 paired
cases. Mean final displacement across all cases fell by 68.2%, with
improvements in each disturbance family and on both seeds. The mean impact
peak rose by 1.9%. Late-hold hand displacement on presses was similar
(24.72 mm with the constant leak and 24.75 mm with the hold).

## Reproduce

From the repository root with the normal MuJoCo environment and Menagerie
revision `cda5236f98383f6fbaa4820c6b18dba892cd087f`:

```sh
python -m scripts.report_acc_leak hold-val --workers 8
python -m scripts.report_acc_leak hold-test --workers 8
```

The validation command writes paired per-episode results to
`runs/acc_hold_arm_val.csv`. The test command writes
[`results/report/data/acc_hold_arm_test.csv`](../results/report/data/acc_hold_arm_test.csv).
The 192-tick setting uses `SNNFixedModel(model, acc_shift=7, acc_hold_ticks=192)`.
