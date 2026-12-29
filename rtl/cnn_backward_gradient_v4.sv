`timescale 1ns/1ps
// Stage2 wrapper: V3-compatible pooled deltas/argmax/mask and original input
// image -> 9 kernel gradients. Does NOT compute Loss or update kernel weights.
// image_data is captured on the FIRST pooled-gradient handshake of each frame
// and remains frozen for the gradient engine, even if the host changes inputs.
module cnn_backward_gradient_v4 #(
    parameter integer IMG_W = 6,
    parameter integer IMG_H = 6,
    parameter integer GRAD_IN_W = 32,
    parameter integer GRAD_OUT_W = 48,
    parameter integer POOL_STORE_W=GRAD_IN_W,
    parameter integer HOLD_IMAGE=1 // set 0 only if image remains stable while busy
)(
    input wire clk,
    input wire rst_n,
    input wire [IMG_W*IMG_H*8-1:0] image_data,
    input wire [(IMG_W-2)*(IMG_H-2)-1:0] relu_mask_frame,
    input wire pooled_grad_valid,
    output wire pooled_grad_ready,
    input wire signed [GRAD_IN_W-1:0] pooled_grad_data,
    input wire [1:0] pooled_argmax,
    output wire gradients_valid,
    input wire gradients_ready,
    output wire [9*GRAD_OUT_W-1:0] gradients_data,
    output wire engine_busy,
    output wire frame_done,
    output wire protocol_error
);
    localparam integer MAP_W=IMG_W-2;
    localparam integer MAP_H=IMG_H-2;
    localparam integer MAP_N=MAP_W*MAP_H;
    localparam integer INDEX_W=(MAP_N<=2)?1:$clog2(MAP_N);

    wire conv_valid, conv_ready, conv_last;
    wire signed [GRAD_IN_W-1:0] conv_delta;
    wire [INDEX_W-1:0] conv_index;
    wire unused_relu_pass, unused_bwd_done;
    // Generic mode retains original snapshot semantics. V11 keeps source
    // image_word immutable until conv-backward done: bypass 6,272 FF here.
    wire [IMG_W*IMG_H*8-1:0] gradient_image;
    generate if (HOLD_IMAGE) begin : OPTIONAL_IMAGE_SNAPSHOT
        reg [IMG_W*IMG_H*8-1:0] image_snapshot;
        localparam integer POOL_N=MAP_N/4;
        localparam integer T_W=(POOL_N<=2)?1:$clog2(POOL_N);
        reg [T_W-1:0] tile_count;
        wire pooled_take=pooled_grad_valid && pooled_grad_ready;
        always @(posedge clk or negedge rst_n) begin
            if(!rst_n) begin
                image_snapshot<=0;tile_count<=0;
            end else if(pooled_take) begin
                if(tile_count==0) image_snapshot<=image_data;
                if(tile_count==POOL_N-1) tile_count<=0;
                else tile_count<=tile_count+1'b1;
            end
        end
        assign gradient_image=image_snapshot;
    end else begin : USE_STABLE_IMAGE
        assign gradient_image=image_data;
    end endgenerate

    cnn_backward_v4 #(.GRAD_W(GRAD_IN_W),.POOL_STORE_W(POOL_STORE_W),.MAP_W(MAP_W),.MAP_H(MAP_H)) backward (
        .clk(clk), .rst_n(rst_n),
        .pooled_grad_valid(pooled_grad_valid),.pooled_grad_ready(pooled_grad_ready),
        .pooled_grad_data(pooled_grad_data),.pooled_argmax(pooled_argmax),
        .relu_mask_frame(relu_mask_frame),
        .conv_grad_valid(conv_valid),.conv_grad_ready(conv_ready),
        .conv_grad_data(conv_delta),.conv_grad_index(conv_index),
        .conv_grad_last(conv_last),.conv_relu_pass(unused_relu_pass),
        .frame_done(unused_bwd_done)
    );

    cnn_gradient_engine_v4 #(
        .IMG_W(IMG_W),.IMG_H(IMG_H),.GRAD_IN_W(GRAD_IN_W),
        .GRAD_OUT_W(GRAD_OUT_W),.HOLD_IMAGE(HOLD_IMAGE)
    ) gradient_engine (
        .clk(clk),.rst_n(rst_n),.image_data(gradient_image),
        .in_valid(conv_valid),.in_ready(conv_ready),
        .in_grad(conv_delta),.in_index(conv_index),.in_last(conv_last),
        .out_valid(gradients_valid),.out_ready(gradients_ready),
        .out_gradients(gradients_data),.busy(engine_busy),
        .frame_done(frame_done),.protocol_error(protocol_error)
    );
endmodule
