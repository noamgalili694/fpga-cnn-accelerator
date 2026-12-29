`timescale 1ns/1ps
// Sim-only subset of Intel altsyncram used by V12 FC.
// NOT included in Quartus .qsf. Do not use this for post-fit timing or
// to validate vendor RAM collision behavior.
module altsyncram #(
    parameter operation_mode = "DUAL_PORT",
    parameter integer width_a = 8,
    parameter integer widthad_a = 12,
    parameter integer numwords_a = 3380,
    parameter integer width_b = 8,
    parameter integer widthad_b = 12,
    parameter integer numwords_b = 3380,
    parameter address_reg_b = "CLOCK0",
    parameter outdata_reg_b = "UNREGISTERED",
    parameter outdata_aclr_b = "NONE",
    parameter ram_block_type = "M10K",
    parameter read_during_write_mode_mixed_ports = "DONT_CARE",
    parameter intended_device_family = "Cyclone V",
    parameter power_up_uninitialized = "TRUE",
    parameter lpm_type = "altsyncram"
) (
    input wire clock0,
    input wire clocken0,
    input wire wren_a,
    input wire [widthad_a-1:0] address_a,
    input wire [width_a-1:0] data_a,
    input wire [widthad_b-1:0] address_b,
    input wire rden_b,
    output reg [width_b-1:0] q_b
);
    reg [width_a-1:0] mem [0:numwords_a-1];
    always @(posedge clock0) if (clocken0) begin
        // On simultaneous same-address read+write, hardware result is
        // unspecified (DONT_CARE). The legal FC protocol does not consume it.
        if (rden_b && address_b < numwords_b) q_b <= mem[address_b];
        if (wren_a && address_a < numwords_a) mem[address_a] <= data_a;
    end
endmodule
