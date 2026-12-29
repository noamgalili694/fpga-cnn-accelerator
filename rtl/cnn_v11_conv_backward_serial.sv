`timescale 1ns/1ps
// V11 Stage4: serially reuse one V10/Stage4 fixed-point gradient engine across
// 4 conv kernels. Consumes Stage3 dFeature values through its existing READ PORT.
// Forward input image and argmax/masks are snapshots from the most recent RUN.
// One frame: 4 lanes x 169 MaxPool deltas -> 4 x 676 dConv -> 36 kernel dW.
// This stage CALCULATES gradients only; there is NO weight update.
module cnn_v11_conv_backward_serial (
    input  wire clk,
    input  wire rst_n,
    input  wire start,
    input  wire [28*28*8-1:0] image_data,
    input  wire [4*169*2-1:0] argmax_data,
    input  wire [4*676-1:0] relu_mask_data,
    output wire [9:0] feature_grad_read_index,
    input  wire signed [31:0] feature_grad_read_data,
    input  wire [5:0] gradient_read_index,
    output wire signed [63:0] gradient_read_data,
    output reg busy,
    output reg done,
    output reg error,
    output reg [31:0] cycles
);
    localparam [1:0] S_IDLE=2'd0, S_FEED=2'd1,
                     S_WAIT_RESULT=2'd2, S_FINISH=2'd3;
    reg [1:0] state;
    reg [1:0] lane;
    reg [7:0] tile_idx;  // 0..168
    reg signed [63:0] gradients [0:35];
    wire [9:0] global_feature_idx = 10'(lane*169 + tile_idx);
    assign feature_grad_read_index=global_feature_idx;
    wire [1:0] selected_argmax=argmax_data[global_feature_idx*2 +: 2];
    wire [675:0] selected_mask=relu_mask_data[lane*676 +: 676];
    wire feed_valid=(state==S_FEED);
    wire feed_ready, out_valid, engine_busy, frame_done, protocol_error;
    wire [9*64-1:0] packed_gradients;
    assign gradient_read_data=(gradient_read_index<36) ? gradients[gradient_read_index] : 64'sd0;

    cnn_backward_gradient_v4 #(
        .IMG_W(28),.IMG_H(28),.GRAD_IN_W(32),.GRAD_OUT_W(64),
        .POOL_STORE_W(9), // exact signed 9-bit FC feature gradients
        .HOLD_IMAGE(0) // Stage17 parent blocks image writes during this operation
    ) conv_gradient (
        .clk(clk),.rst_n(rst_n),.image_data(image_data),
        .relu_mask_frame(selected_mask),
        .pooled_grad_valid(feed_valid),.pooled_grad_ready(feed_ready),
        .pooled_grad_data(feature_grad_read_data),
        .pooled_argmax(selected_argmax),
        .gradients_valid(out_valid),.gradients_ready(1'b1),
        .gradients_data(packed_gradients),
        .engine_busy(engine_busy),.frame_done(frame_done),
        .protocol_error(protocol_error)
    );
    genvar grad_lane, grad_tap;
    generate for(grad_lane=0;grad_lane<4;grad_lane=grad_lane+1) begin : GRAD_BANK
        for(grad_tap=0;grad_tap<9;grad_tap=grad_tap+1) begin : GRAD_TAP
            always @(posedge clk or negedge rst_n) begin
                if(!rst_n) gradients[grad_lane*9+grad_tap]<=64'sd0;
                else if(state==S_WAIT_RESULT && out_valid && lane==2'(grad_lane))
                    gradients[grad_lane*9+grad_tap]<=packed_gradients[grad_tap*64 +: 64];
            end
        end
    end endgenerate
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; lane<=0;tile_idx<=0;
            busy<=1'b0;done<=1'b0;error<=1'b0;cycles<=0;
        end else begin
            if(protocol_error) error<=1'b1;
            if(start && state!=S_IDLE) error<=1'b1;
            case(state)
                S_IDLE: if(start) begin
                    state<=S_FEED;lane<=0;tile_idx<=0;
                    busy<=1'b1;done<=1'b0;error<=1'b0;cycles<=0;
                end
                S_FEED: begin
                    cycles<=cycles+1'b1;
                    if(feed_valid && feed_ready) begin
                        if(tile_idx==8'd168) begin
                            tile_idx<=0;
                            state<=S_WAIT_RESULT;
                        end else tile_idx<=tile_idx+1'b1;
                    end
                end
                S_WAIT_RESULT: begin
                    cycles<=cycles+1'b1;
                    if(out_valid) begin
                        if(lane==2'd3) state<=S_FINISH;
                        else begin
                            lane<=lane+1'b1;
                            tile_idx<=0;
                            state<=S_FEED;
                        end
                    end
                end
                S_FINISH: begin
                    cycles<=cycles+1'b1;
                    busy<=1'b0;done<=1'b1;state<=S_IDLE;
                end
                default: begin state<=S_IDLE;error<=1'b1;busy<=1'b0;end
            endcase
        end
    end
endmodule
