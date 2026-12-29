`timescale 1ns/1ps
// V12: 2x2 row-major maxpool, stride 2; bit-exact stable argmax on ties.
// Timing optimization: prefetch both upper-row pixels on odd-row/even-column
// input, then use a BALANCED (2-level) 4-way signed comparison on the
// subsequent odd-column input. The x->out_data path no longer includes a
// variable (x-1) index plus a serial chain of three comparators.
// No external latency change: one result is emitted on each odd-row/odd-col
// input handshake. Stalls retain data and the two prefetch registers.
module cnn_maxpool2x2_stream #(
    parameter integer DATA_W = 24,
    parameter integer MAP_W = 4,
    parameter integer MAP_H = 4
) (
    input wire clk, input wire rst_n,
    input wire in_valid, output wire in_ready,
    input wire signed [DATA_W-1:0] in_data,
    output reg out_valid, input wire out_ready,
    output reg signed [DATA_W-1:0] out_data,
    output reg [1:0] out_argmax,
    output reg out_last
);
    localparam integer XW = (MAP_W<=2) ? 1 : $clog2(MAP_W);
    localparam integer YW = (MAP_H<=2) ? 1 : $clog2(MAP_H);
    reg [XW-1:0] x;
    reg [YW-1:0] y;
    reg signed [DATA_W-1:0] top_row [0:MAP_W-1];
    reg signed [DATA_W-1:0] top_left_q, top_right_q, bottom_left_q;

    assign in_ready = !out_valid || out_ready;
    wire take_in = in_valid && in_ready;

    // A and B are the two pixels from the previous row (registered one
    // input transfer before this result). C is the bottom-left pixel.
    wire pick_top_right = $signed(top_right_q) > $signed(top_left_q);
    wire signed [DATA_W-1:0] top_best =
        pick_top_right ? top_right_q : top_left_q;
    wire [1:0] top_idx = pick_top_right ? 2'd1 : 2'd0;

    wire pick_bottom_right = $signed(in_data) > $signed(bottom_left_q);
    wire signed [DATA_W-1:0] bottom_best =
        pick_bottom_right ? in_data : bottom_left_q;
    wire [1:0] bottom_idx = pick_bottom_right ? 2'd3 : 2'd2;

    wire pick_bottom = $signed(bottom_best) > $signed(top_best);
    wire signed [DATA_W-1:0] tile_best =
        pick_bottom ? bottom_best : top_best;
    wire [1:0] tile_argmax = pick_bottom ? bottom_idx : top_idx;

    initial begin
        if (DATA_W<2 || MAP_W<2 || MAP_H<2 || (MAP_W%2) || (MAP_H%2))
            $error("V12 MaxPool requires even MAP_W/MAP_H >= 2");
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x <= 0; y <= 0;
            top_left_q <= 0; top_right_q <= 0; bottom_left_q <= 0;
            out_valid <= 0; out_data <= 0; out_argmax <= 0; out_last <= 0;
            for (integer k=0;k<MAP_W;k=k+1) top_row[k] <= 0;
        end else begin
            if (out_valid && out_ready) out_valid <= 1'b0;
            if (take_in) begin
                if (!y[0]) begin
                    top_row[x] <= in_data;
                end else if (!x[0]) begin
                    bottom_left_q <= in_data;
                    top_left_q  <= top_row[x];
                    top_right_q <= top_row[x + 1'b1];
                end else begin
                    out_data <= tile_best;
                    out_argmax <= tile_argmax;
                    out_last <= (x==MAP_W-1 && y==MAP_H-1);
                    out_valid <= 1'b1;
                end
                if (x==MAP_W-1) begin
                    x <= 0;
                    if (y==MAP_H-1) y <= 0;
                    else y <= y + 1'b1;
                end else x <= x + 1'b1;
            end
        end
    end
endmodule
