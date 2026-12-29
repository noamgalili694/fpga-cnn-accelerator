`timescale 1ns/1ps
// Parameterized streaming 3x3 window generator (stride 1 / zero padding).
// Synchronous 1-entry window output. The pixel source must hold data while
// !pixel_ready. No source pixels from the next frame may start early.
// Packed window pixels [8*i +: 8], i = row*3+col.
module cnn_window_generator_param #(
    parameter integer IMAGE_W = 6,
    parameter integer IMAGE_H = 6
)(
    input  wire                     clk,
    input  wire                     rst_n,
    input  wire                     frame_start_valid,
    output wire                     frame_start_ready,
    input  wire                     pixel_valid,
    output wire                     pixel_ready,
    input  wire signed [7:0]       pixel_data,
    output reg                      window_valid,
    input  wire                     window_ready,
    output reg  [71:0]              window_pixels,
    output reg  [((IMAGE_H<=4)?1:$clog2(IMAGE_H-2))-1:0] window_row,
    output reg  [((IMAGE_W<=4)?1:$clog2(IMAGE_W-2))-1:0] window_col,
    output reg                      window_last,
    output reg                      frame_done,
    output wire                     busy
);
    localparam integer CW=(IMAGE_W<=2)?1:$clog2(IMAGE_W);
    localparam integer RW=(IMAGE_H<=2)?1:$clog2(IMAGE_H);
    localparam integer OW=(IMAGE_W<=4)?1:$clog2(IMAGE_W-2);
    localparam integer OH=(IMAGE_H<=4)?1:$clog2(IMAGE_H-2);
    localparam [1:0] S_IDLE=2'd0, S_STREAM=2'd1, S_DRAIN=2'd2;
    reg [1:0] state;
    reg [CW-1:0] col_idx;
    reg [RW-1:0] row_idx;
    reg [7:0] line_prev1 [0:IMAGE_W-1];
    reg [7:0] line_prev2 [0:IMAGE_W-1];
    reg [7:0] top_tap [0:1];
    reg [7:0] mid_tap [0:1];
    reg [7:0] bot_tap [0:1];
    wire frame_accept = frame_start_valid && frame_start_ready;
    wire pixel_accept = pixel_valid && pixel_ready;
    wire window_accept = window_valid && window_ready;

    assign busy = (state != S_IDLE);
    assign frame_start_ready = rst_n && (state == S_IDLE);
    // Keep input paused while there is a pending complete window.
    assign pixel_ready = rst_n && (state == S_STREAM) && !window_valid;

    initial begin
        if (IMAGE_W<3 || IMAGE_H<3)
            $error("cnn_window_generator_param requires IMAGE_W,H >= 3");
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            row_idx <= {RW{1'b0}};
            col_idx <= {CW{1'b0}};
            window_valid <= 1'b0;
            window_pixels <= 72'd0;
            window_row <= {OH{1'b0}};
            window_col <= {OW{1'b0}};
            window_last <= 1'b0;
            frame_done <= 1'b0;
            top_tap[0] <= 0; top_tap[1] <= 0;
            mid_tap[0] <= 0; mid_tap[1] <= 0;
            bot_tap[0] <= 0; bot_tap[1] <= 0;
            for(integer k=0;k<IMAGE_W;k=k+1) begin
                line_prev1[k] <= 0;
                line_prev2[k] <= 0;
            end
        end else begin
            frame_done <= 1'b0;
            case(state)
                S_IDLE: begin
                    if (frame_accept) begin
                        state <= S_STREAM;
                        row_idx <= 0;
                        col_idx <= 0;
                        window_valid <= 0;
                        window_last <= 0;
                        top_tap[0] <= 0; top_tap[1] <= 0;
                        mid_tap[0] <= 0; mid_tap[1] <= 0;
                        bot_tap[0] <= 0; bot_tap[1] <= 0;
                        for(integer k=0;k<IMAGE_W;k=k+1) begin
                            line_prev1[k] <= 0;
                            line_prev2[k] <= 0;
                        end
                    end
                end
                S_STREAM: begin
                    if (window_accept)
                        window_valid <= 0;
                    if (pixel_accept) begin
                        line_prev2[col_idx] <= line_prev1[col_idx];
                        line_prev1[col_idx] <= pixel_data;
                        top_tap[1] <= top_tap[0];
                        top_tap[0] <= line_prev2[col_idx];
                        mid_tap[1] <= mid_tap[0];
                        mid_tap[0] <= line_prev1[col_idx];
                        bot_tap[1] <= bot_tap[0];
                        bot_tap[0] <= pixel_data;
                        if (row_idx>=2 && col_idx>=2) begin
                            window_valid <= 1;
                            window_row <= OH'(row_idx - 2);
                            window_col <= OW'(col_idx - 2);
                            window_last <= (row_idx==IMAGE_H-1 && col_idx==IMAGE_W-1);
                            window_pixels[ 0 +: 8] <= top_tap[1];
                            window_pixels[ 8 +: 8] <= top_tap[0];
                            window_pixels[16 +: 8] <= line_prev2[col_idx];
                            window_pixels[24 +: 8] <= mid_tap[1];
                            window_pixels[32 +: 8] <= mid_tap[0];
                            window_pixels[40 +: 8] <= line_prev1[col_idx];
                            window_pixels[48 +: 8] <= bot_tap[1];
                            window_pixels[56 +: 8] <= bot_tap[0];
                            window_pixels[64 +: 8] <= pixel_data;
                        end
                        if (col_idx==IMAGE_W-1) begin
                            col_idx <= 0;
                            if (row_idx != IMAGE_H-1)
                                row_idx <= row_idx+1'b1;
                        end else col_idx <= col_idx+1'b1;
                        if (row_idx==IMAGE_H-1 && col_idx==IMAGE_W-1)
                            state <= S_DRAIN;
                    end
                end
                S_DRAIN: begin
                    if (window_accept) begin
                        window_valid <= 0;
                        frame_done <= 1;
                        state <= S_IDLE;
                    end
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
