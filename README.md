# From One Neuron to an FPGA CNN Accelerator

**A self-directed RTL engineering project — from neural-network fundamentals to handwritten-digit recognition on a physical DE10-Nano FPGA.**

`SystemVerilog` · `Cyclone V` · `Quartus Prime` · `ModelSim` · `Avalon-MM` · `JTAG`

I started this project with a question: **How does a neural network learn, and what does it take to implement one in hardware?**

I began with a four-input perceptron, then progressively explored convolution, activation, pooling, classification, backpropagation, and FPGA integration. Along the way, I used AI-assisted development as a learning and debugging tool, while validating behavior against Python golden models, running simulations, examining compilation results, and testing on real hardware.

The current release, **V12**, takes a handwritten digit drawn on a PC and calculates the prediction in SystemVerilog RTL on a Cyclone V FPGA. Python prepares the input; the FPGA performs inference.

**Engineering highlights:** physical digit recognition, two-lane FC equivalence with a 50% reduction in reported MAC cycles compared with the serial reference, and full golden-model regression of the consolidated RTL.

## Hardware demonstration

| Metric | Current V12 |
|---|---|
| FPGA platform | Terasic DE10-Nano (Cyclone V, 5CSEBA6U23I7) |
| Input | 28 × 28 grayscale pixels |
| Convolution | Four 3 × 3 kernels |
| Classifier | 676 features → 10 output classes |
| Model parameters | **6,806** |
| Host interface | USB-Blaster / JTAG, Avalon-MM |
| Demonstrated operation | Handwritten-digit inference on physical hardware |

Example result from a previous physical V12 run:

```text
V12 DIGIT PREDICTION: 8
...
  class 8 = 45241
...
V12 PC -> JTAG -> FPGA INFERENCE COMPLETE
```

Selected observed handwritten-digit predictions from the previous physical V12 demonstration:

| Drawn digit | FPGA prediction | Winning raw class score |
|---:|---:|---:|
| 3 | 3 | 95,591 |
| 7 | 7 | 118,573 |
| 8 | 8 | 45,241 |

The ten outputs are signed 48-bit raw class scores, not calibrated probabilities. These selected examples demonstrate the operating hardware path; they are not a representative accuracy test.

## Architecture

![V12 hardware inference architecture: host and trained checkpoint, JTAG and Avalon-MM, convolution, Leaky ReLU and max-pooling, fully connected classifier, and argmax](docs/v12_architecture.png)

The V12 forward datapath processes an image using four convolution kernels, each with a 3 × 3 window. After activation and 2 × 2 max-pooling, the feature maps are flattened into 676 inputs for the parallel fully connected classifier. Argmax selects the highest-scoring class.

| Stage | Tensor or output |
|---|---|
| Input | 28 × 28 × 1 |
| Valid convolution | 26 × 26 × 4 |
| Leaky ReLU | 26 × 26 × 4 |
| MaxPool, 2 × 2 | 13 × 13 × 4 |
| Flatten | 676 features |
| Fully connected | 10 scores |
| Argmax | Digit 0–9 |

### Parameter storage

| Parameter type | Count | Representation |
|---|---:|---|
| Convolution weights | 36 | Signed INT8 |
| Fully connected weights | 6,760 | Signed INT8 |
| Fully connected biases | 10 | Signed INT32 |
| **Total** | **6,806** | |

The included Stage21 checkpoint (Seed 0, joint training, Epoch 3) is loaded through JTAG before inference. The loader reads back and compares every parameter, not just a sample.

The design also includes backward and weight-update logic. Training and inference were tested on hardware in earlier project revisions, while V12's frozen and joint training paths were checked against golden reference vectors in ModelSim. The current interactive V12 demo loads the trained checkpoint; it does not train on the drawn digit.

## Resource utilization & performance

### Quartus Fitter resource utilization

![V12 Quartus resource utilization showing logic and placement, memory, DSP, I/O, clocking and routing resources](docs/v12_resource_utilization.png)

The following values are taken directly from the original Quartus Fitter Resource Usage Summary for the successful V12 build on 2026-12-28, before the RTL-directory refactor. Percentages are calculated from the report's counts (Quartus displays rounded integer percentages).

| Resource | Used / available | Utilization |
|---|---:|---:|
| ALMs needed (logic utilization) | 26,870 / 41,910 | 64.1% |
| ALMs used in final placement | 30,935 / 41,910 | 73.8% |
| LABs partially or completely used | 3,960 / 4,191 | **94.5%** |
| Primary logic registers | 30,748 / 83,820 | 36.7% |
| Secondary logic registers | 3,532 / 83,820 | 4.2% |
| M10K blocks | 16 / 553 | 2.9% |
| Block memory bits used | 85,430 / 5,662,720 | 1.5% |
| Block memory implementation bits | 163,840 / 5,662,720 | 2.9% |
| DSP blocks | 10 / 112 | 8.9% |
| I/O pins | 6 / 314 | 1.9% |
| Global clocks | 2 / 16 | 12.5% |
| Fractional PLLs | 0 / 6 | 0.0% |
| JTAG interfaces | 1 / 1 | 100.0% |

The Fitter reported 34,280 dedicated logic registers, 27,723 combinational ALUTs used for logic, and 10,821 route-through ALUTs. Average total interconnect usage was 32.3%, with peak total interconnect usage of 62.5%.

**Engineering takeaway:** the design requires approximately 64% of the device's ALMs, but nearly 95% of LABs are partially or completely occupied. Final placement and logic-utilization estimates are distinct metrics; LAB occupancy highlights packing and placement pressure even though DSPs and block memory retain significant headroom.

See the [complete resource breakdown](results/v12_resource_utilization.md) and [original Fitter CSV export](results/cnn_v12_de10_nano-Resource%20Usage%20Summary.csv).

Previously recorded timing results from the same development-phase build were positive setup slack (+1.848 ns at 100 °C and +1.797 ns at −40 °C). Timing values still need confirmation against the original STA report; the resource counts above have been checked against the original Fitter CSV. No fresh Quartus build has yet been verified after the directory refactor.

### FC equivalence and processing cycles

| FC configuration | Reported MAC processing cycles | Reduction vs serial | Scope |
|---|---:|---:|---|
| Serial reference (1 lane) | 6,760 | Baseline | Reference datapath |
| **Parallel (2 lanes)** | **3,380** | **50%** | Final-layout ModelSim regression |
| Parallel (10 lanes) | 676 | 90% | Exploratory RTL simulation |

Both parallel configurations matched the serial reference on three test frames. The ten-lane configuration is not claimed to be the deployed hardware. These are FC processing counters, not measured end-to-end CNN latency or throughput.

### Training-path timing in simulation

| Command case | Reported cycles |
|---|---:|
| No weight update | 25,117 |
| Frozen mode, FC update | 38,651 |
| Joint mode, FC + convolution update | 115,095 |

These are synthetic regression results. See [performance evidence and measurement scope](results/v12_performance_summary.md) for exact log excerpts and validation boundaries.

## The development journey

![Development journey from a single four-input neuron to convolution, FPGA bring-up, training, MNIST scaling and V12 hardware inference](docs/development_journey.png)

| Milestone | What I explored and verified |
|---|---|
| Single neuron | Four binary inputs, weights, bias and activation. All 16 input combinations were checked in RTL against expected results. |
| Small CNN | Convolution, ReLU and MaxPool on a 6 × 6 input; compared RTL against a Python golden model. |
| FPGA bring-up | Learned the Quartus workflow, including synthesis, timing analysis, Platform Designer, Avalon-MM integration and JTAG debug. |
| On-chip learning | Added backward propagation, gradients and weight updates; progressed to multi-image and multi-kernel training experiments. |
| Scaling to MNIST | Extended the datapath to 28 × 28 and investigated numerical stability, memory inference and resource limitations. |
| V12 | Integrated a parallel FC architecture and PC-to-FPGA digit inference, then consolidated the RTL source tree and reran regression tests. |

I deliberately keep this repository focused on the latest V12 implementation rather than distributing every experimental design revision. Earlier module names are preserved where they are reused in the current design.

## Verification and engineering results

After consolidating the RTL files, the following ModelSim regression tests passed on **2026-12-29**:

| Test | Result | Evidence |
|---|---|---|
| Forward MaxPool equivalence | PASS | RTL equivalence testbench |
| Parallel FC equivalence | PASS | RTL equivalence testbench |
| Frozen training | PASS | Golden comparison; FC updates with convolution frozen |
| Joint training | PASS | Golden comparison; convolution and FC updates |
| Parameter readback | PASS | Full comparison of all 6,806 values at checkpoints |

The frozen and joint regressions each used 20 training samples, 10 validation samples, and one epoch of **synthetic fixtures**, not MNIST accuracy tests. Frozen mode executed 18 weight updates and zero convolution backward launches; joint mode executed 19 updates and 19 convolution backward launches.

See [V12 RTL layout regression](results/v12_layout_regression.md) for details, and the included [Quartus resource reports](results/) for the previous hardware build.

**Validation boundary:** the physical handwritten-digit inference demo was verified before the RTL-directory refactor. The refactored source passed the ModelSim tests above. A fresh Quartus build and a complete hardware rerun from a clean GitHub clone remain to be verified.

## Repository structure

```text
fpga-cnn-accelerator/
├── rtl/             # Current V12 SystemVerilog modules
├── tb/              # Testbenches and verification references
├── sim/             # ModelSim regression scripts
├── custom_ip/       # Platform Designer Avalon-MM IP packaging
├── quartus/         # Project, constraints and Qsys system
├── python/          # Golden models and vector-generation utilities
├── system_console/  # Tcl hardware-integration scripts
├── pc_digit_demo/   # Drawing GUI, checkpoint loader and inference script
├── weights/         # Included trained checkpoint
├── vectors/         # Regression fixtures
├── results/         # Verification and Quartus resource reports
└── docs/            # Architecture and development diagrams
```

### Key RTL entry points

| File | Role |
|---|---|
| [de10_nano_cnn_v11_stage17_jtag_top.sv](rtl/de10_nano_cnn_v11_stage17_jtag_top.sv) | DE10-Nano FPGA top-level |
| [cnn_v11_mnist28_classifier_avalon.sv](rtl/cnn_v11_mnist28_classifier_avalon.sv) | Classifier and training control / Avalon interface |
| [cnn_v11_mnist28_avalon_forward.sv](rtl/cnn_v11_mnist28_avalon_forward.sv) | Forward interface and convolution path |
| [cnn_v12_fc_parallel.sv](rtl/cnn_v12_fc_parallel.sv) | V12 parallel FC datapath |
| [cnn_v11_feature_bram.sv](rtl/cnn_v11_feature_bram.sv) | On-chip feature storage |
| [cnn_v11_fc_backward_serial.sv](rtl/cnn_v11_fc_backward_serial.sv) | FC backward logic |
| [cnn_v11_conv_backward_serial.sv](rtl/cnn_v11_conv_backward_serial.sv) | Convolution backward logic |
| [cnn_v11_weight_update_serial.sv](rtl/cnn_v11_weight_update_serial.sv) | Weight-update logic |

The matching Avalon slave wrapper in `custom_ip/` is retained with its Platform Designer component descriptor. The FPGA project preserves the original module and entity names to avoid changing the validated internal design.

## Run the project

### Simulation

From the repository root in the ModelSim Transcript, run the following scripts one at a time:

```tcl
do sim/run_v12_pool_equiv.do
do sim/run_v12_fc_equiv.do
do sim/run_v12_frozen.do
do sim/run_v12_joint.do
```

If a simulation is still loaded, run `quit -sim` before starting the next script.

### FPGA bring-up workflow

Tools and hardware: Quartus Prime Lite 18.1, ModelSim, Platform Designer, System Console, Python 3 with the drawing GUI's required packages, and a DE10-Nano board.

1. Open `quartus/jtag_cnn_v11_stage17.qsys` in Platform Designer, ensure the custom Avalon-MM component in `custom_ip/` is discoverable, and generate the synthesis HDL/IP output.
2. Open `quartus/cnn_v12_de10_nano.qpf`, verify the project settings and compile using Quartus.
3. Use Quartus Programmer to configure the board with the generated SOF.

This is the intended build workflow; a clean rebuild from this reorganized repository is pending. The previously verified SOF and generated Quartus databases are not included in the Git source tree.

### Interactive inference (with compatible V12 hardware already programmed)

In Quartus **System Console**, change directory to the repository root:

```tcl
cd {C:/path/to/fpga-cnn-accelerator}
get_service_paths master
unset -nocomplain V12_CKPT_STAGE17_ROOT V12_CKPT_SEED V12_CKPT_EPOCH
source pc_digit_demo/load_stage21_checkpoint.tcl
```

Expected checkpoint-loader success message:

```text
V12 CHECKPOINT LOAD + FULL READBACK: ALL 6806 PARAMETERS MATCH (seed=0 epoch=3)
V12 TRAINED WEIGHTS READY FOR HANDWRITTEN DIGIT INFERENCE
```

In a separate terminal, from the repository root:

```powershell
python pc_digit_demo/draw_digit.py
```

Draw a digit and export the input vector using the GUI. In **System Console**:

```tcl
source pc_digit_demo/run_on_fpga.tcl
```

Repeat the drawing/export and inference steps for another digit. Reload the checkpoint after programming the SOF or losing the initialized weight state. The repository includes only the default Seed 0 / Epoch 3 trained checkpoint.

## What's next?

- **Performance:** extend the existing FC component benchmark to full inference; measure core latency, sustained throughput, Fmax and end-to-end JTAG transfer overhead separately.
- **Architecture:** extend the verified serial/parallel FC equivalence and cycle-count comparison with a controlled resource and timing sweep using identical inputs, numeric formats and constraints.
- **PPA:** build on the previous Quartus resource measurements, revalidate the reorganized V12 build, and evaluate power estimates and area/performance trade-offs.
- **Accuracy and robustness:** expand held-out MNIST evaluation and improve the training / quantization strategy.
- **System integration:** improve the host-to-FPGA interface and automate the demo workflow.

The goal is to turn a working prototype into a platform for studying AI-accelerator architecture and making measurable hardware design trade-offs.

## Author

**Noam Galili** — RTL Design Engineer

Personal engineering project focused on learning AI accelerator architecture, RTL design, FPGA implementation and hardware verification.
