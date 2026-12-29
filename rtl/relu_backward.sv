`timescale 1ns/1ps
// Stage22 opt: exact symmetric half rounding in one add + arithmetic shift.
// Leaky branch implements sign(x)*ceil(abs(x)/2), including min-negative.
// No extra pipeline latency, no I/O or ready-valid changes.
module relu_backward #(
    parameter integer GRAD_W = 32,
    parameter integer INDEX_W = 4
)(
    input  wire                     in_valid,
    output wire                     in_ready,
    input  wire signed [GRAD_W-1:0] in_grad,
    input  wire                     in_relu_mask,
    input  wire [INDEX_W-1:0]       in_index,
    input  wire                     in_last,
    output wire                     out_valid,
    input  wire                     out_ready,
    output wire signed [GRAD_W-1:0] out_grad,
    output wire [INDEX_W-1:0]       out_index,
    output wire                     out_last
);
    assign out_valid = in_valid;
    assign in_ready = out_ready;
`ifdef V10_EXPERIMENTAL_LEAKY
    // For x >= 0: (x+1)>>>1. For x < 0: x>>>1.
    // Sign extended (GRAD_W+1) avoids positive max overflow.
    wire signed [GRAD_W:0] gradient_ext =
        $signed({in_grad[GRAD_W-1],in_grad});
    wire signed [GRAD_W:0] round_bias =
        $signed({{GRAD_W{1'b0}},~in_grad[GRAD_W-1]});
    wire signed [GRAD_W:0] leak_half = (gradient_ext + round_bias) >>> 1;
    assign out_grad = in_relu_mask ? in_grad : leak_half[GRAD_W-1:0];
`else
    assign out_grad = in_relu_mask ? in_grad : {GRAD_W{1'b0}};
`endif
    assign out_index = in_index;
    assign out_last = in_last;
endmodule
