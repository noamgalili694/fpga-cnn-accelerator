`timescale 1ns/1ps
module cnn_v11_feature_bram_unit_tb;
  reg clk=0; always #5 clk=~clk;
  reg rst_n=0, frame_start=0, write_en=0, last_write=0;
  reg [1:0] write_addr=0;
  reg [47:0] write_data=0;
  reg [1:0] read_index=0;
  wire signed [23:0] read_data;
  wire frame_valid;
  cnn_v11_feature_bram #(.LANES(2),.POOL_N(2)) dut (
    .clk(clk),.rst_n(rst_n),.frame_start(frame_start),
    .write_en(write_en),.last_write(last_write),
    .write_addr(write_addr),.write_data(write_data),
    .read_index(read_index),.read_data(read_data),.frame_valid(frame_valid)
  );
  task automatic sample(input [1:0] idx,input signed [23:0] expected);
    begin
      @(negedge clk);read_index=idx;
      @(posedge clk);#1;
      if(read_data !== expected) $fatal(1,"Feature BRAM read idx=%0d got=%0d expected=%0d",idx,read_data,expected);
    end
  endtask
  initial begin
    repeat(3) @(negedge clk);rst_n=1;
    @(negedge clk);frame_start=1;
    @(posedge clk);#1;
    if(frame_valid!==0 || read_data!==0)$fatal(1,"BRAM frame invalidation failed");
    @(negedge clk);frame_start=0;write_en=1;write_addr=0;write_data={24'sd5,24'sd3};
    @(negedge clk);write_addr=1;write_data={24'sd1,-24'sd2};last_write=1;
    @(negedge clk);write_en=0;last_write=0;
    if(frame_valid!==1)$fatal(1,"BRAM completed frame not valid");
    sample(0,24'sd3);sample(1,-24'sd2);sample(2,24'sd5);sample(3,24'sd1);
    // Verify output remains registered when read index changes combinationally.
    @(negedge clk);read_index=2;#1;
    if(read_data!==24'sd1)$fatal(1,"BRAM output is asynchronous, expected registered data");
    @(posedge clk);#1;
    if(read_data!==24'sd5)$fatal(1,"BRAM latency wrong");
    @(negedge clk);frame_start=1;
    @(posedge clk);#1;
    if(read_data!==0 || frame_valid!==0)$fatal(1,"BRAM invalidation failed on next frame");
    $display("CNN V11 FEATURE BRAM REGISTERED READ UNIT: ALL CHECKS PASSED");
    $finish;
  end
endmodule
