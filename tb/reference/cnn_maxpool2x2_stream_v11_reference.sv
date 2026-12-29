`timescale 1ns/1ps
// 2x2 max pooling, stride=2, row-major input, one pixel per handshake.
// EVEN map WIDTH and HEIGHT >= 2. Full backpressure; no drops.
// Argmax encoding: 0=top-left, 1=top-right, 2=bottom-left, 3=bottom-right.
// Ties go to the earliest pixel in row-major order.
module cnn_maxpool2x2_stream_v11_reference #(
    parameter integer DATA_W = 24,
    parameter integer MAP_W  = 4,
    parameter integer MAP_H  = 4
)(
    input  wire                         clk,
    input  wire                         rst_n,
    input  wire                         in_valid,
    output wire                         in_ready,
    input  wire signed [DATA_W-1:0]     in_data,
    output reg                          out_valid,
    input  wire                         out_ready,
    output reg  signed [DATA_W-1:0]     out_data,
    output reg  [1:0]                   out_argmax,
    output reg                          out_last
);
    localparam integer XW = (MAP_W <= 2) ? 1 : $clog2(MAP_W);
    localparam integer YW = (MAP_H <= 2) ? 1 : $clog2(MAP_H);
    reg [XW-1:0] x;
    reg [YW-1:0] y;
    reg signed [DATA_W-1:0] top_row [0:MAP_W-1];
    reg signed [DATA_W-1:0] bottom_left;

    // An output pending without downstream acceptance stops upstream input.
    assign in_ready = !out_valid || out_ready;
    wire take_in = in_valid && in_ready;

    reg signed [DATA_W-1:0] selected;
    reg [1:0] selected_idx;
    always @* begin
        selected = top_row[(x == 0) ? 0 : (x - 1'b1)];
        selected_idx = 2'd0;
        if ($signed(top_row[x]) > $signed(selected)) begin
            selected = top_row[x];
            selected_idx = 2'd1;
        end
        if ($signed(bottom_left) > $signed(selected)) begin
            selected = bottom_left;
            selected_idx = 2'd2;
        end
        if ($signed(in_data) > $signed(selected)) begin
            selected = in_data;
            selected_idx = 2'd3;
        end
    end

    initial begin
        if (DATA_W < 2 || MAP_W < 2 || MAP_H < 2 || (MAP_W % 2) || (MAP_H % 2))
            $error("MaxPool requires DATA_W>=2 and even MAP_W/MAP_H>=2");
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x <= {XW{1'b0}};
            y <= {YW{1'b0}};
            bottom_left <= {DATA_W{1'b0}};
            out_valid <= 1'b0;
            out_data <= {DATA_W{1'b0}};
            out_argmax <= 2'd0;
            out_last <= 1'b0;
            for (integer k=0; k<MAP_W; k=k+1)
                top_row[k] <= {DATA_W{1'b0}};
        end else begin
            if (out_valid && out_ready)
                out_valid <= 1'b0;
            if (take_in) begin
                if (!y[0])
                    top_row[x] <= in_data;
                else if (!x[0])
                    bottom_left <= in_data;
                else begin
                    // Each odd-row/odd-column pixel completes one 2x2 tile.
                    out_data <= selected;
                    out_argmax <= selected_idx;
                    out_last <= (x == MAP_W-1 && y == MAP_H-1);
                    out_valid <= 1'b1;
                end
                if (x == MAP_W-1) begin
                    x <= {XW{1'b0}};
                    if (y == MAP_H-1)
                        y <= {YW{1'b0}}; // next frame starts automatically
                    else
                        y <= y + 1'b1;
                end else begin
                    x <= x + 1'b1;
                end
            end
        end
    end
endmodule
