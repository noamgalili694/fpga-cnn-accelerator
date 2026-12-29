`timescale 1ns/1ps
// Production-size 676x10 signed MAC/CSR protocol equivalence against Stage17.
module v12_fc_parallel_equiv_tb;
    localparam integer F=676, C=10, N=F*C, LANES=2;
    reg clk=0, rst_n=0, start=0;
    always #5 clk=~clk;
    reg weight_wr_en=0, bias_wr_en=0;
    reg [12:0] weight_wr_index=0;
    reg [7:0] weight_wr_data=0;
    reg [3:0] bias_wr_index=0;
    reg [31:0] bias_wr_data=0;
    reg train_weight_wr_en=0, train_bias_wr_en=0;
    reg [12:0] train_weight_wr_index=0;
    reg signed [7:0] train_weight_wr_data=0;
    reg [3:0] train_bias_wr_index=0;
    reg signed [31:0] train_bias_wr_data=0;
    reg [12:0] backward_weight_index=0;
    reg [3:0] train_bias_rd_index=0,score_rd_index=0;
    wire [9:0] old_feat_index,new_feat_index;
    reg signed [23:0] feat_mem [0:F-1];
    reg signed [23:0] old_feat_q,new_feat_q;
    wire signed [7:0] old_weight_q,new_weight_q;
    wire signed [31:0] old_bias_q,new_bias_q;
    wire signed [47:0] old_score,new_score;
    wire [3:0] old_pred,new_pred;
    wire old_busy,new_busy,old_done,new_done,old_error,new_error;
    wire [31:0] old_mac,new_mac;
    integer i,j,t,frame;
    always @(posedge clk) begin
       old_feat_q<=feat_mem[old_feat_index];
       new_feat_q<=feat_mem[new_feat_index];
    end

    cnn_v11_fc_serial #(.SYNC_FEATURE_INPUT(1)) ref_fc (
      .clk(clk),.rst_n(rst_n),.start(start),.feature_index(old_feat_index),.feature_data(old_feat_q),
      .weight_wr_en(weight_wr_en),.weight_wr_index(weight_wr_index),.weight_wr_data(weight_wr_data),
      .bias_wr_en(bias_wr_en),.bias_wr_index(bias_wr_index),.bias_wr_data(bias_wr_data),
      .backward_weight_index(backward_weight_index),.backward_weight_data(old_weight_q),
      .train_weight_wr_en(train_weight_wr_en),.train_weight_wr_index(train_weight_wr_index),
      .train_weight_wr_data(train_weight_wr_data),
      .train_bias_wr_en(train_bias_wr_en),.train_bias_wr_index(train_bias_wr_index),
      .train_bias_wr_data(train_bias_wr_data),
      .train_bias_rd_index(train_bias_rd_index),.train_bias_rd_data(old_bias_q),
      .score_rd_index(score_rd_index),.score_rd_data(old_score),
      .predicted_digit(old_pred),.busy(old_busy),.done(old_done),.error(old_error),.mac_cycles(old_mac));
    cnn_v12_fc_parallel #(.SYNC_FEATURE_INPUT(1),.LANES(LANES)) fast_fc (
      .clk(clk),.rst_n(rst_n),.start(start),.feature_index(new_feat_index),.feature_data(new_feat_q),
      .weight_wr_en(weight_wr_en),.weight_wr_index(weight_wr_index),.weight_wr_data(weight_wr_data),
      .bias_wr_en(bias_wr_en),.bias_wr_index(bias_wr_index),.bias_wr_data(bias_wr_data),
      .backward_weight_index(backward_weight_index),.backward_weight_data(new_weight_q),
      .train_weight_wr_en(train_weight_wr_en),.train_weight_wr_index(train_weight_wr_index),
      .train_weight_wr_data(train_weight_wr_data),
      .train_bias_wr_en(train_bias_wr_en),.train_bias_wr_index(train_bias_wr_index),
      .train_bias_wr_data(train_bias_wr_data),
      .train_bias_rd_index(train_bias_rd_index),.train_bias_rd_data(new_bias_q),
      .score_rd_index(score_rd_index),.score_rd_data(new_score),
      .predicted_digit(new_pred),.busy(new_busy),.done(new_done),.error(new_error),.mac_cycles(new_mac));

    initial begin
      for(i=0;i<F;i=i+1)feat_mem[i]=((i*97)%256)-128;
      repeat(5) @(negedge clk);
      rst_n=1;
      // Host initializes all 6760 weights, preserving class-major layout.
      for(i=0;i<N;i=i+1)begin
        @(negedge clk);weight_wr_en=1;
        weight_wr_index=i;weight_wr_data=(i*17 + (i/13)*5 + 131) % 256;
      end
      @(negedge clk);weight_wr_en=0;
      for(i=0;i<C;i=i+1)begin
        @(negedge clk);bias_wr_en=1;bias_wr_index=i;
        bias_wr_data=(i*12345)-50000;
      end
      @(negedge clk);bias_wr_en=0;
      // Sweep addresses from multiple banks, including first/last and signs.
      for(i=0;i<N;i=i+113)begin
        @(negedge clk);backward_weight_index=i;
        @(negedge clk); #1;
        if(old_weight_q!==new_weight_q)
          $fatal(1,"V12 FC weight read mismatch idx=%0d old=%0d new=%0d",i,$signed(old_weight_q),$signed(new_weight_q));
      end
      for(frame=0;frame<3;frame=frame+1) begin
        if(frame==2) begin
          // Exercise the exact Training weight-write port on all class banks.
          for(i=0;i<C;i=i+1)begin
            @(negedge clk);train_weight_wr_en=1;
            train_weight_wr_index=i*F + (i*47)%F;
            train_weight_wr_data=(i*29)-117;
          end
          @(negedge clk);train_weight_wr_en=0;
          for(i=0;i<C;i=i+1)begin
            @(negedge clk);train_bias_wr_en=1;
            train_bias_wr_index=i;
            train_bias_wr_data=(i*54321)-120000;
          end
          @(negedge clk);train_bias_wr_en=0;
          for(i=0;i<C;i=i+1)begin
            @(negedge clk);backward_weight_index=i*F + (i*47)%F;
            @(negedge clk); #1;
            if(old_weight_q!==new_weight_q)
              $fatal(1,"V12 FC training-write readback mismatch class=%0d",i);
          end
        end
        // Each frame exercises a distinct signed feature pattern; third also updates weights.
        for(i=0;i<F;i=i+1)feat_mem[i]=((i*(frame==0 ? 97:(frame==1 ? 59:71))+31*frame)%256)-128;
        @(negedge clk);start=1;
        @(negedge clk);start=0;
        t=0;
        while ((!old_done || !new_done) && t<7500)begin
          @(negedge clk);t=t+1;
        end
        if(!old_done || !new_done)
          $fatal(1,"V12 FC timeout old_done=%b new_done=%b",old_done,new_done);
        if(old_error || new_error) $fatal(1,"V12 FC sticky error");
        for(j=0;j<C;j=j+1)begin
          score_rd_index=j;#1;
          if(old_score!==new_score)
            $fatal(1,"V12 FC score mismatch frame=%0d class=%0d serial=%0d fast=%0d",frame,j,$signed(old_score),$signed(new_score));
        end
        if(old_pred!==new_pred)
          $fatal(1,"V12 FC prediction mismatch frame=%0d old=%0d fast=%0d",frame,old_pred,new_pred);
        if(old_mac!==N || new_mac!==(N/LANES))
          $fatal(1,"V12 FC MAC count old=%0d fast=%0d expected=%0d/%0d",old_mac,new_mac,N,N/LANES);
        $display("V12 FC 2-LANE EQUIV PASS frame=%0d prediction=%0d old_mac=%0d new_mac=%0d",frame,new_pred,old_mac,new_mac);
      end
      $display("V12 FC PARALLEL: ALL CHECKS PASSED");
      $finish;
    end
endmodule
