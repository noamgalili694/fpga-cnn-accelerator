# V12 performance evidence and measurement scope

## FC parallelism — verified in ModelSim

The final-layout ModelSim transcript from 2026-12-29 includes the following exact lines:

```text
V12 FC 2-LANE EQUIV PASS frame=0 prediction=3 old_mac=6760 new_mac=3380
V12 FC 2-LANE EQUIV PASS frame=1 prediction=7 old_mac=6760 new_mac=3380
V12 FC 2-LANE EQUIV PASS frame=2 prediction=9 old_mac=6760 new_mac=3380
V12 FC PARALLEL: ALL CHECKS PASSED
```

The same transcript retains an earlier exploratory ten-lane regression:

```text
V12 FC 10-LANE EQUIV PASS frame=0 prediction=3 old_mac=6760 new_mac=676
V12 FC 10-LANE EQUIV PASS frame=1 prediction=7 old_mac=6760 new_mac=676
V12 FC 10-LANE EQUIV PASS frame=2 prediction=9 old_mac=6760 new_mac=676
V12 FC PARALLEL: ALL CHECKS PASSED
```

The reported counters reflect the FC MAC processing phase. The 2-lane design reduces the counter by 50%; the exploratory 10-lane configuration by 90%. The number of arithmetic MAC operations is unchanged. This is not a measurement of full CNN latency or throughput. The ten-lane case is not asserted to be the deployed V12 hardware configuration.

## Synthetic training-regression timing

The same transcript records 20 training samples, 10 validation samples and one epoch in each mode. All golden checks passed.

| Command case | Reported cycles | Scope |
|---|---:|---|
| No parameter update needed | 25,117 | Frozen / joint fixture |
| FC update requested | 38,651 | Frozen mode |
| FC and convolution update requested | 115,095 | Joint mode |

These are command cycle counts from simulation, not measurements of JTAG transfer latency or actual FPGA end-to-end time. See [layout regression](v12_layout_regression.md) for the complete status.

## Original Quartus Fitter resource results

The original Quartus Fitter Resource Usage Summary CSV for the successful V12 build from 2026-12-28 confirms these resource figures:

| Metric | Result |
|---|---:|
| ALMs | 26,870 |
| Registers | 34,280 |
| M10K blocks | 16 |
| DSP blocks | 10 |
| LAB occupancy | 3,960 / 4,191 (~94.5%) |
| Free LABs | 231 |

The build predates consolidation of the RTL directories. These resource counts were checked against the original Fitter CSV; see [complete resource utilization](v12_resource_utilization.md). Previously recorded setup slack was +1.848 ns at 100 °C and +1.797 ns at −40 °C; these timing figures still require confirmation against the original Timing Analyzer report. The resource CSV exports are from the previous build.

## Hardware demonstrations

Selected observations: drawn digits 3, 7 and 8 were identified correctly by the physical DE10-Nano during original V12 interactive inference tests, with winning signed raw scores 95,591, 118,573 and 45,241 respectively. These are selected demo cases, not a statistically meaningful accuracy measurement. The RTL source was reorganized afterward; the new directory layout passed the simulation regression.

## Measurement boundaries

- **Verified:** ModelSim functional equivalence and golden regression after RTL consolidation; selected physical V12 digit predictions before consolidation.
- **Verified from original Fitter CSV:** previous successful V12 build resource counts. **Still to confirm from raw timing report:** reported setup slack.
- **Remaining:** clean rebuild and hardware rerun from the current repository; end-to-end inference latency, sustained throughput, Fmax, and power under specified conditions; representative held-out accuracy; controlled resource/timing sweep of lane configurations.
