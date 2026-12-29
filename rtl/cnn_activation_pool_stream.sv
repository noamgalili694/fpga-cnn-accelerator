`timescale 1ns/1ps
// Standalone post-Convolution stage; does not replace Unified V2 or its CSR.
// Captures every ReLU derivative bit for future backpropagation.
module cnn_activation_pool_stream #(
    parameter integer DATA_W = 24,
    parameter integer MAP_W = 4,
    parameter integer MAP_H = 4
)(
    input  wire                         clk,
    input  wire                         rst_n,
    input  wire                         in_valid,
    output wire                         in_ready,
    input  wire signed [DATA_W-1:0]     in_data,
    output wire                         out_valid,
    input  wire                         out_ready,
    output wire signed [DATA_W-1:0]     out_data,
    output wire [1:0]                   out_argmax,
    output wire                         out_last,
    output reg  [MAP_W*MAP_H-1:0]       relu_mask_frame,
    output reg                          relu_mask_frame_valid
);
    localparam integer COUNT_W = (MAP_W*MAP_H <= 2) ? 1 : $clog2(MAP_W*MAP_H);
    reg [COUNT_W-1:0] pixel_count;
    wire relu_valid, relu_ready, relu_mask;
    wire signed [DATA_W-1:0] relu_data;
    wire transfer = relu_valid && relu_ready;

    cnn_relu_stream #(.DATA_W(DATA_W)) relu (
        .in_valid(in_valid), .in_ready(in_ready), .in_data(in_data),
        .out_valid(relu_valid), .out_ready(relu_ready),
        .out_data(relu_data), .out_relu_mask(relu_mask)
    );
    cnn_maxpool2x2_stream #(.DATA_W(DATA_W),.MAP_W(MAP_W),.MAP_H(MAP_H)) pool (
        .clk(clk), .rst_n(rst_n),
        .in_valid(relu_valid), .in_ready(relu_ready), .in_data(relu_data),
        .out_valid(out_valid), .out_ready(out_ready), .out_data(out_data),
        .out_argmax(out_argmax), .out_last(out_last)
    );
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pixel_count <= {COUNT_W{1'b0}};
            relu_mask_frame <= {(MAP_W*MAP_H){1'b0}};
            relu_mask_frame_valid <= 1'b0;
        end else begin
            relu_mask_frame_valid <= 1'b0;
            if (transfer) begin
                relu_mask_frame[pixel_count] <= relu_mask;
                if (pixel_count == MAP_W*MAP_H-1) begin
                    pixel_count <= {COUNT_W{1'b0}};
                    relu_mask_frame_valid <= 1'b1;
                end else
                    pixel_count <= pixel_count + 1'b1;
            end
        end
    end
endmodule
