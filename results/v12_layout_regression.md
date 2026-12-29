# V12 RTL Layout Regression

Date: 2026-12-29
Simulator: ModelSim

All RTL source modules were consolidated under rtl/.
No functional RTL changes were introduced.

## Verification Results

| Test | Result |
|---|---|
| Forward MaxPool Equivalence | PASS |
| FC Parallel Equivalence | PASS |
| Frozen Training Golden Comparison | PASS |
| Joint Training Golden Comparison | PASS |
| 6,806 Parameter Readback | PASS |

## Training Regression

| Metric | Frozen | Joint |
|---|---:|---:|
| Training samples | 20 | 20 |
| Validation samples | 10 | 10 |
| Epochs | 1 | 1 |
| Weight updates | 18 | 19 |
| Conv backward launches | 0 | 19 |

All golden-model checks passed.

These tests use synthetic regression fixtures, not MNIST.
Results demonstrate RTL functional correctness against
the reference model, not production classification accuracy.

Physical hardware inference was demonstrated before the
repository layout refactoring. A fresh Quartus build has
not yet been verified after the directory changes.
