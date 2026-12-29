# V12 Quartus Fitter resource utilization

**Source:** original Quartus Fitter Resource Usage Summary exported on 2026-12-28 from the successful V12 DE10-Nano implementation (Cyclone V 5CSEBA6U23I7), before consolidation of the RTL directories. Values below were checked against the original CSV. Percentages are recalculated from raw counts to one decimal place; Quartus reports rounded integer percentages.

![Resource utilization](../docs/v12_resource_utilization.png)

## Logic and placement

| Resource | Used | Available | Utilization |
|---|---:|---:|---:|
| ALMs needed | 26,870 | 41,910 | 64.1% |
| ALMs used in final placement | 30,935 | 41,910 | 73.8% |
| LABs partially or completely used | 3,960 | 4,191 | 94.5% |
| Primary logic registers | 30,748 | 83,820 | 36.7% |
| Secondary logic registers | 3,532 | 83,820 | 4.2% |

The Fitter reported low packing difficulty. Of the final-placement ALMs, 3,928 were used for both LUT logic and registers, 15,561 for LUT logic, 11,446 for registers, and none as memory. It estimates that 5,349 ALMs are recoverable by dense packing and 1,284 are unavailable (1,085 due to LAB-wide signal conflicts and 199 due to LAB input limits). The Fitter's estimate is 30,935 − 5,349 + 1,284 = 26,870 ALMs needed. LAB occupancy does not mean that an equivalent fraction of all ALMs is fully utilized; the reported LABs may be partly occupied.

| Additional count | Result |
|---|---:|
| Dedicated logic registers | 34,280 |
| Design implementation registers | 31,293 |
| Routing optimization registers | 2,987 |
| Combinational ALUTs for logic | 27,723 |
| Combinational ALUT route-throughs | 10,821 |
| Logic LABs | 3,960 |
| Memory LABs | 0 |

## Memory and compute

| Resource | Used | Available | Utilization |
|---|---:|---:|---:|
| M10K blocks | 16 | 553 | 2.9% |
| Block memory bits | 85,430 | 5,662,720 | 1.5% |
| Block memory implementation bits | 163,840 | 5,662,720 | 2.9% |
| DSP blocks | 10 | 112 | 8.9% |
| MLAB memory bits | 0 | — | — |

The 16 allocated M10K blocks account for 163,840 physical implementation bits. The reported used memory capacity is different from the physical allocation.

## Interfaces, clocks and dedicated resources

| Resource | Used | Available | Utilization |
|---|---:|---:|---:|
| I/O pins | 6 | 314 | 1.9% |
| Clock pins | 1 | 8 | 12.5% |
| Dedicated input pins | 3 | 21 | 14.3% |
| Global clocks | 2 | 16 | 12.5% |
| Quadrant clocks | 0 | 66 | 0.0% |
| Horizontal periphery clocks | 0 | 18 | 0.0% |
| Fractional PLLs | 0 | 6 | 0.0% |
| JTAG | 1 | 1 | 100.0% |
| SERDES transmitters | 0 | 100 | 0.0% |
| SERDES receivers | 0 | 100 | 0.0% |
| ASMI | 0 | 1 | 0.0% |
| CRC | 0 | 1 | 0.0% |
| Remote update | 0 | 1 | 0.0% |
| Oscillator | 0 | 1 | 0.0% |
| Impedance control | 0 | 4 | 0.0% |
| Hard memory controllers | 0 | 1 | 0.0% |

The report lists zero virtual pins and zero utilization of the listed HPS peripherals. The JTAG interface is the only dedicated hard interface in the rows above with full occupancy; this is expected for the selected debug/programming interface and is not the same kind of placement constraint as LAB occupancy.

## Routing

| Interconnect metric | Total | Horizontal | Vertical |
|---|---:|---:|---:|
| Average utilization | 32.3% | 32.2% | 32.9% |
| Peak utilization | 62.5% | 61.3% | 66.3% |

## Interpretation and validation scope

High LAB occupancy is the primary reported placement-pressure signal. Other resource classes, especially hard memories and DSPs, retain substantial capacity. A future architecture comparison should therefore examine memory mapping, ALM packing and placement as well as arithmetic parallelism.

These values are post-fit statistics from the prior successful physical V12 build, not from a fresh compile after the directory refactor. They do not establish power, Fmax or end-to-end inference throughput. The original Fitter CSV remains the authoritative source.

[Original Resource Usage Summary CSV](cnn_v12_de10_nano-Resource%20Usage%20Summary.csv) · [Resource Utilization by Entity CSV](cnn_v12_de10_nano-Resource%20Utilization%20by%20Entity.csv)
