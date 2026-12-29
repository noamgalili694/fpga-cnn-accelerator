`timescale 1ns/1ps
// CNN V4 backward stage: V3-compatible pooled gradients + V3 metadata ->
// row-major dL/d(Convolution) stream for the FUTURE convolution gradient engine.
// This module does NOT yet update the kernel or compute Loss / dL/dPool.
//
// Input stream: exactly POOL_N signed gradients, each with its 2-bit argmax,
// in the same row-major pool-cell order as V3 feature_map_data/feature_argmax.
// ReLU mask: complete MAP_W*MAP_H-bit packed mask from the corresponding
// V3 frame, bit i = (pre-ReLU convolution output i > 0).
// Latch the entire mask on the FIRST accepted pool gradient of a frame.
// No new frame input is accepted until the 16-cell (default) output drains.
module cnn_backward_v4 #(
    parameter integer GRAD_W = 32,
    parameter integer POOL_STORE_W = GRAD_W,
    parameter integer MAP_W  = 4,
    parameter integer MAP_H  = 4
)(
    input  wire                       clk,
    input  wire                       rst_n,
    input  wire                       pooled_grad_valid,
    output wire                       pooled_grad_ready,
    input  wire signed [GRAD_W-1:0]   pooled_grad_data,
    input  wire [1:0]                 pooled_argmax,
    input  wire [MAP_W*MAP_H-1:0]     relu_mask_frame,
    output wire                       conv_grad_valid,
    input  wire                       conv_grad_ready,
    output wire signed [GRAD_W-1:0]   conv_grad_data,
    output wire [((MAP_W*MAP_H<=2)?1:$clog2(MAP_W*MAP_H))-1:0] conv_grad_index,
    output wire                       conv_grad_last,
    output wire                       conv_relu_pass,
    output reg                        frame_done
);
    localparam integer MAP_N = MAP_W * MAP_H;
    localparam integer INDEX_W = (MAP_N<=2)?1:$clog2(MAP_N);

    wire pool_out_valid, pool_out_ready, pool_out_last;
    wire signed [GRAD_W-1:0] pool_out_grad;
    wire [INDEX_W-1:0] pool_out_idx;
    reg [MAP_N-1:0] mask_q;
    reg frame_active;
    wire tile_take = pooled_grad_valid && pooled_grad_ready;
    wire output_take = conv_grad_valid && conv_grad_ready;

    maxpool_backward #(.GRAD_W(GRAD_W),.STORE_W(POOL_STORE_W),.MAP_W(MAP_W),.MAP_H(MAP_H)) pool_bwd (
        .clk(clk),.rst_n(rst_n),
        .in_valid(pooled_grad_valid),.in_ready(pooled_grad_ready),
        .in_grad(pooled_grad_data),.in_argmax(pooled_argmax),
        .out_valid(pool_out_valid),.out_ready(pool_out_ready),
        .out_grad(pool_out_grad),.out_index(pool_out_idx),
        .out_last(pool_out_last)
    );

    assign conv_relu_pass = mask_q[pool_out_idx];
    relu_backward #(.GRAD_W(GRAD_W),.INDEX_W(INDEX_W)) relu_bwd (
        .in_valid(pool_out_valid),.in_ready(pool_out_ready),
        .in_grad(pool_out_grad),.in_relu_mask(conv_relu_pass),
        .in_index(pool_out_idx),.in_last(pool_out_last),
        .out_valid(conv_grad_valid),.out_ready(conv_grad_ready),
        .out_grad(conv_grad_data),.out_index(conv_grad_index),
        .out_last(conv_grad_last)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mask_q <= {MAP_N{1'b0}};
            frame_active <= 1'b0;
            frame_done <= 1'b0;
        end else begin
            frame_done <= 1'b0;
            if (tile_take && !frame_active) begin
                mask_q <= relu_mask_frame;
                frame_active <= 1'b1;
            end
            if (output_take && conv_grad_last) begin
                frame_active <= 1'b0;
                frame_done <= 1'b1;
            end
        end
    end
endmodule
