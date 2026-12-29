`timescale 1ns/1ps
// Combinational ReLU, elastic ready/valid pass-through.
// Data and derivative mask are meaningful only when out_valid is asserted.
module cnn_relu_stream #(
    parameter integer DATA_W = 24
)(
    input  wire                         in_valid,
    output wire                         in_ready,
    input  wire signed [DATA_W-1:0]     in_data,
    output wire                         out_valid,
    input  wire                         out_ready,
    output wire signed [DATA_W-1:0]     out_data,
    output wire                         out_relu_mask
);
    assign out_valid = in_valid;
    assign in_ready  = out_ready;
    // This bit continues to indicate whether the PRE-activation is > 0.
    // In experimental Leaky mode, a zero bit means use the negative-slope
    // derivative; it does NOT mean a zero gradient.
    assign out_relu_mask = ($signed(in_data) > 0);
`ifdef V10_EXPERIMENTAL_LEAKY
    // Leaky ReLU slope = 1/2 for x <= 0. For negative odd INT values,
    // signed arithmetic shift rounds toward negative infinity (-3 -> -2).
    // Quantized, integer-only experimental path; compare against baseline.
    assign out_data = out_relu_mask ? in_data : ($signed(in_data) >>> 1);
`else
    // Unmodified V9/V10 standard ReLU behavior.
    assign out_data = out_relu_mask ? in_data : {DATA_W{1'b0}};
`endif
endmodule
