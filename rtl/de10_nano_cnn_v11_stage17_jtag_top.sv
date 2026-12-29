`timescale 1ns/1ps
// DE10-Nano 5CSEBA6U23I7: physical JTAG-only CNN V11 bring-up.
// jtag_cnn_v11_stage17 is generated in Platform Designer (not handwritten HDL).
module de10_nano_cnn_v11_stage17_jtag_top (
    input  wire       FPGA_CLK1_50,
    input  wire [0:0] KEY,
    output wire [3:0] LED
);
    // Quartus FPGA power-up value; KEY0 is available for manual recovery.
    reg [1:0] reset_release_sync = 2'b00;
    reg [25:0] heartbeat_counter;
    wire rst_n_sync = reset_release_sync[1];
    always @(posedge FPGA_CLK1_50 or negedge KEY[0]) begin
        if (!KEY[0]) reset_release_sync <= 2'b00;
        else         reset_release_sync <= {reset_release_sync[0],1'b1};
    end
    jtag_cnn_v11_stage17 u_jtag_cnn_v11_stage17 (
        .clk_clk(FPGA_CLK1_50),
        .reset_reset_n(rst_n_sync)
    );
    always @(posedge FPGA_CLK1_50 or negedge rst_n_sync) begin
        if (!rst_n_sync) heartbeat_counter<=26'd0;
        else             heartbeat_counter<=heartbeat_counter+26'd1;
    end
    assign LED = {heartbeat_counter[25],3'b000};
endmodule
