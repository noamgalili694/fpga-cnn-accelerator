# FPGA CNN Accelerator

A self-directed RTL engineering project, progressing from a single artificial neuron to a CNN accelerator running on a physical DE10-Nano FPGA.

## Overview

The current V12 implementation performs handwritten digit recognition using a SystemVerilog hardware datapath.

## Architecture

- 28x28 grayscale input
- Four 3x3 convolution kernels
- Leaky ReLU activation
- 2x2 max pooling
- Fully connected classifier
- Ten output classes
- 6,806 model parameters
- JTAG and Avalon-MM interface

## Hardware Demonstration

Handwritten digits are drawn on a PC, converted to input vectors, and transferred over JTAG to the FPGA.

The classification is computed by the FPGA itself, not by Python.

V12 inference has been demonstrated on a physical DE10-Nano board using a trained checkpoint. Earlier project revisions also explored on-chip backpropagation and weight updates.

## Development Journey

1. Single-neuron implementation and verification
2. Convolution, activation and pooling
3. FPGA bring-up with Quartus
4. On-chip training experiments
5. Scaling to 28x28 MNIST images
6. V12 hardware digit recognition

## Tools and Technologies

- SystemVerilog
- Intel Quartus Prime 18.1 Lite
- ModelSim
- Platform Designer
- Python
- Avalon-MM
- JTAG
- DE10-Nano / Cyclone V

## Repository Structure

- rtl/ - Current V12 RTL
- reference_v10/ - Reused forward-path modules
- reference_v10_backward/ - Reused backward-path modules
- tb/ - Verification testbenches
- sim/ - Simulation scripts
- quartus/ - FPGA project and constraints
- custom_ip/ - Avalon-MM IP integration
- python/ - Golden models and verification utilities
- pc_digit_demo/ - Handwritten digit demonstration
- weights/ - Trained checkpoint
- vectors/ - Regression test vectors
- results/ - Quartus resource reports

## Current Status

Hardware inference is operational.

The supplied demo checkpoint is Seed 0, Joint Training, Epoch 3.
The project is an experimental engineering platform, not a production-grade digit classifier.

## Roadmap

- Benchmark inference latency and throughput
- Analyze hardware resource utilization
- Evaluate serial versus parallel architectures
- Improve model accuracy and numerical stability
- Explore power, performance and area trade-offs

## Author

Noam Galili - RTL Design Engineer
