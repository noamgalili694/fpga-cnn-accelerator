`timescale 1ns/1ps
// Stage17 Avalon-MM adaptation, 9-bit WORD address, full 32-bit accesses only.
// Designed to be instantiated by Platform Designer; no alteration of V11 arithmetic.
module cnn_v11_stage17_avalon_slave (
    input  wire        clk,
    input  wire        rst_n,
    input  wire [8:0]  avs_s0_address,
    input  wire        avs_s0_read,
    input  wire        avs_s0_write,
    input  wire [31:0] avs_s0_writedata,
    input  wire [3:0]  avs_s0_byteenable,
    output wire [31:0] avs_s0_readdata,
    output wire        avs_s0_waitrequest
);
    // System Console uses master_write_32, whose byteenable must be 4'b1111.
    // Unsupported partial writes are deliberately ignored; no wait states.
    wire full_write = avs_s0_write && (&avs_s0_byteenable);
    assign avs_s0_waitrequest = 1'b0;
    wire [31:0] cnn_readdata;
    // Distinct Stage17 hardware identity: do not mistake an older SOF for V11.
    assign avs_s0_readdata = (avs_s0_read && avs_s0_address==9'h14F)
                            ? 32'h4D4E3137 : cnn_readdata; // MN17
    cnn_v11_mnist28_classifier_avalon cnn (
        .clk(clk), .rst_n(rst_n),
        .avs_address(avs_s0_address),
        .avs_read(avs_s0_read), .avs_write(full_write),
        .avs_writedata(avs_s0_writedata), .avs_readdata(cnn_readdata)
    );
endmodule
