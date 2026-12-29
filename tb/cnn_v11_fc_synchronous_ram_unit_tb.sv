`timescale 1ns/1ps
// New OPT1 actual sequential RAM test; validates one-port prefetch, MAC result,
// host CSR-style reads after two clocks, and train write followed by second RUN.
module cnn_v11_fc_synchronous_ram_unit_tb;
    reg clk=0; always #5 clk=~clk;
    reg rst_n=0,start=0,weight_wr_en=0,train_weight_wr_en=0;
    reg [12:0] weight_wr_index=0, train_weight_wr_index=0, read_index=0;
    reg [7:0] weight_wr_data=0;
    reg signed [7:0] train_weight_wr_data=0;
    wire [9:0] feature_index;
    reg signed [23:0] features[0:3];
    wire signed [23:0] feature_data=features[feature_index];
    wire signed [7:0] read_data;
    reg [3:0] score_idx=0;
    wire signed [47:0] score_rd_data;
    wire [3:0] predicted;
    wire busy,done,error;
    wire [31:0] mac_cycles;
    wire signed [31:0] unused_bias_rd;
    cnn_v11_fc_serial #(.FEATURES(4),.CLASSES(3),.NUM_WEIGHTS(12)) dut (
        .clk(clk),.rst_n(rst_n),.start(start),.feature_index(feature_index),.feature_data(feature_data),
        .weight_wr_en(weight_wr_en),.weight_wr_index(weight_wr_index),.weight_wr_data(weight_wr_data),
        .bias_wr_en(1'b0),.bias_wr_index(4'd0),.bias_wr_data(32'd0),
        .backward_weight_index(read_index),.backward_weight_data(read_data),
        .train_weight_wr_en(train_weight_wr_en),.train_weight_wr_index(train_weight_wr_index),
        .train_weight_wr_data(train_weight_wr_data),
        .train_bias_wr_en(1'b0),.train_bias_wr_index(4'd0),.train_bias_wr_data(32'd0),
        .train_bias_rd_index(4'd0),.train_bias_rd_data(unused_bias_rd),
        .score_rd_index(score_idx),.score_rd_data(score_rd_data),
        .predicted_digit(predicted),.busy(busy),.done(done),.error(error),.mac_cycles(mac_cycles)
    );
    task automatic write_weight(input integer idx, input integer value);
        begin
            @(negedge clk);weight_wr_index=idx;weight_wr_data=value;weight_wr_en=1;
            @(negedge clk);weight_wr_en=0;
        end
    endtask
    task automatic run_and_check(input integer expected_digit,input integer expected_score0);
        integer count;
        begin
            @(negedge clk);start=1;
            @(negedge clk);start=0;
            count=0;
            while(!done && count<45)begin @(negedge clk);count=count+1;end
            if(!done || error || busy || predicted!==expected_digit || mac_cycles!==12)
                $fatal(1,"FC sync run failed done=%b err=%b pred=%0d expected=%0d mac=%0d",done,error,predicted,expected_digit,mac_cycles);
            score_idx=0;#1;
            if(score_rd_data !== expected_score0)
                $fatal(1,"FC sync score class0=%0d expected=%0d",score_rd_data,expected_score0);
        end
    endtask
    initial begin
        features[0]=2;features[1]=-1;features[2]=3;features[3]=1;
        repeat(3) @(negedge clk);rst_n=1;
        write_weight(0,1);write_weight(1,2);write_weight(2,3);write_weight(3,4);
        write_weight(4,1);write_weight(5,0);write_weight(6,0);write_weight(7,0);
        write_weight(8,-1);write_weight(9,-1);write_weight(10,-1);write_weight(11,-1);
        run_and_check(0,13);
        read_index=2;repeat(2) @(negedge clk);#1;
        if(read_data!==8'sd3) $fatal(1,"Host sync read index2 failed: %d",read_data);
        @(negedge clk);train_weight_wr_en=1;train_weight_wr_index=2;train_weight_wr_data=-8'sd2;
        @(negedge clk);train_weight_wr_en=0;
        read_index=2;repeat(2) @(negedge clk);#1;
        if(read_data!==-8'sd2) $fatal(1,"Train sync write/read index2 failed: %d",read_data);
        run_and_check(1,-2);
        $display("STAGE17 OPT1 SYNC FC RAM UNIT: ALL CHECKS PASSED");
        $finish;
    end
endmodule
