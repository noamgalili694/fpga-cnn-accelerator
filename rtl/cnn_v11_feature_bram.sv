`timescale 1ns/1ps
// Diagnostic candidate: same cycle semantics as original, but isolate each RAM
// into an explicit single-clock Simple Dual-Port RAM entity.
// No reset of RAM contents or read output; only control metadata is reset.
module cnn_v11_feature_bram_bank #(
    parameter integer POOL_N=169,
    parameter integer ADDR_W=(POOL_N<=2)?1:$clog2(POOL_N)
)(
    input  wire                 clk,
    input  wire                 write_en,
    input  wire [ADDR_W-1:0]    write_addr,
    input  wire signed [23:0]   write_data,
    input  wire [ADDR_W-1:0]    read_addr,
    output reg  signed [23:0]   read_data
);
    (* ramstyle = "M10K" *) reg signed [23:0] ram [0:POOL_N-1];
    always @(posedge clk) begin
        if (write_en)
            ram[write_addr] <= write_data;
    end
    always @(posedge clk) begin
        read_data <= ram[read_addr];
    end
endmodule

module cnn_v11_feature_bram #(
    parameter integer LANES=4,
    parameter integer POOL_N=169,
    parameter integer ADDR_W=(POOL_N<=2)?1:$clog2(POOL_N),
    parameter integer INDEX_W=(LANES*POOL_N<=2)?1:$clog2(LANES*POOL_N)
)(
    input wire clk,
    input wire rst_n,
    input wire frame_start,
    input wire write_en,
    input wire last_write,
    input wire [ADDR_W-1:0] write_addr,
    input wire [LANES*24-1:0] write_data,
    input wire [INDEX_W-1:0] read_index,
    output wire signed [23:0] read_data,
    output reg frame_valid
);
    wire [LANES*24-1:0] rd_packed;
    reg [LANES-1:0] read_select_q;
    genvar bank_idx;
    generate for(bank_idx=0;bank_idx<LANES;bank_idx=bank_idx+1) begin : BANK
        wire chosen = (read_index >= (bank_idx*POOL_N)) &&
                      (read_index < ((bank_idx+1)*POOL_N));
        wire [ADDR_W-1:0] local_addr = ADDR_W'(read_index - INDEX_W'(bank_idx*POOL_N));
        cnn_v11_feature_bram_bank #(.POOL_N(POOL_N),.ADDR_W(ADDR_W)) u_mem (
            .clk(clk),
            .write_en(write_en),.write_addr(write_addr),
            .write_data($signed(write_data[bank_idx*24 +:24])),
            .read_addr(local_addr),
            .read_data(rd_packed[bank_idx*24 +:24])
        );
        always @(posedge clk or negedge rst_n) begin
            if (!rst_n) read_select_q[bank_idx]<=1'b0;
            else read_select_q[bank_idx]<=chosen;
        end
    end endgenerate
    reg signed [23:0] muxed_data;
    integer mux_lane;
    always @* begin
        muxed_data=24'sd0;
        for (mux_lane=0;mux_lane<LANES;mux_lane=mux_lane+1)
            if(read_select_q[mux_lane]) muxed_data=$signed(rd_packed[mux_lane*24 +:24]);
    end
    assign read_data = (frame_valid && (|read_select_q)) ? muxed_data : 24'sd0;
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) frame_valid<=1'b0;
        else if(frame_start) frame_valid<=1'b0;
        else if(write_en && last_write) frame_valid<=1'b1;
    end
endmodule
