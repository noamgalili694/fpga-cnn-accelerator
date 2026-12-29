`timescale 1ns/1ps
module cnn_v11_fc_feature_bram_pipeline_tb;
 reg clk=0;always #5 clk=~clk;
 reg rst_n=0,start=0,weight_wr_en=0,bias_wr_en=0;
 reg [12:0] weight_wr_index=0;
 reg [7:0] weight_wr_data=0;
 reg [3:0] bias_wr_index=0;
 reg [31:0] bias_wr_data=0;
 wire [9:0] feature_index;
 wire signed [23:0] feature_data;
 reg frame_start=0,write_en=0,last_write=0;
 reg [0:0] write_addr=0;
 reg [47:0] write_data=0;
 reg [3:0] score_rd_index=0;
 wire signed [47:0] score_rd_data;
 wire [3:0] predicted_digit;
 wire busy,done,error;
 wire [31:0] mac_cycles;
 wire [7:0] unused_bp;
 wire [31:0] unused_bias;
 wire frame_valid;
 cnn_v11_feature_bram #(.LANES(2),.POOL_N(2)) feat_mem (
  .clk(clk),.rst_n(rst_n),.frame_start(frame_start),
  .write_en(write_en),.last_write(last_write),.write_addr(write_addr),
  .write_data(write_data),.read_index(feature_index[1:0]),
  .read_data(feature_data),.frame_valid(frame_valid));
 cnn_v11_fc_serial #(.FEATURES(4),.CLASSES(3),.SYNC_FEATURE_INPUT(1)) fc (
  .clk(clk),.rst_n(rst_n),.start(start),
  .feature_index(feature_index),.feature_data(feature_data),
  .weight_wr_en(weight_wr_en),.weight_wr_index(weight_wr_index),.weight_wr_data(weight_wr_data),
  .bias_wr_en(bias_wr_en),.bias_wr_index(bias_wr_index),.bias_wr_data(bias_wr_data),
  .backward_weight_index(13'd0),.backward_weight_data(unused_bp),
  .train_weight_wr_en(1'b0),.train_weight_wr_index(13'd0),.train_weight_wr_data(8'sd0),
  .train_bias_wr_en(1'b0),.train_bias_wr_index(4'd0),.train_bias_wr_data(32'sd0),
  .train_bias_rd_index(4'd0),.train_bias_rd_data(unused_bias),
  .score_rd_index(score_rd_index),.score_rd_data(score_rd_data),
  .predicted_digit(predicted_digit),.busy(busy),.done(done),.error(error),.mac_cycles(mac_cycles)
 );
 reg signed [7:0] w[0:11];integer j,cycles;
 task automatic check_score(input [3:0] idx,input signed [47:0] expected);
  begin
   score_rd_index=idx;#1;
   if(score_rd_data!==expected)$fatal(1,"FC class %0d got %0d expected %0d",idx,score_rd_data,expected);
  end
 endtask
 initial begin
  w[0]=1;w[1]=2;w[2]=3;w[3]=4;
  w[4]=-1;w[5]=1;w[6]=0;w[7]=2;
  w[8]=2;w[9]=-3;w[10]=1;w[11]=0;
  repeat(3)@(negedge clk);rst_n=1;
  for(j=0;j<12;j=j+1)begin
   @(negedge clk);weight_wr_en=1;weight_wr_index=j;weight_wr_data=w[j];
  end
  @(negedge clk);weight_wr_en=0;frame_start=1;
  @(negedge clk);frame_start=0;write_en=1;write_addr=0;write_data={24'sd5,24'sd3};
  @(negedge clk);write_addr=1;write_data={24'sd1,-24'sd2};last_write=1;
  @(negedge clk);write_en=0;last_write=0;
  if(!frame_valid)$fatal(1,"Features not loaded");
  @(negedge clk);start=1;
  @(negedge clk);start=0;
  cycles=0;
  begin : WAIT_FINISH
   forever begin
    @(negedge clk);cycles=cycles+1;
    if(done && !busy)disable WAIT_FINISH;
    if(cycles>40)$fatal(1,"Timed out waiting for sync FC");
   end
  end
  check_score(0,48'sd18);check_score(1,-48'sd3);check_score(2,48'sd17);
  if(predicted_digit!==4'd0 || error)$fatal(1,"Wrong FC argmax or error");
  if(mac_cycles!==32'd12)$fatal(1,"FC lost one-MAC-per-cycle throughput: %0d",mac_cycles);
  $display("CNN V11 FC+FEATURE BRAM READ-AHEAD UNIT: ALL CHECKS PASSED");
  $finish;
 end
endmodule
