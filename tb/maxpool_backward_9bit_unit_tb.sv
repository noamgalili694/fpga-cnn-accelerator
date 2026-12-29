`timescale 1ns/1ps
// Stage17 V11 9-bit pooled-gradient storage vs legacy 32-bit storage.
// Both must have cycle-exact valid/ready/index/last and identical output.
module maxpool_backward_9bit_unit_tb;
  reg clk=0;
  always #5 clk=~clk;
  reg rst_n=0;
  reg in_valid=0;
  wire in_ready_full, in_ready_compact;
  reg signed [31:0] in_grad=0;
  reg [1:0] in_argmax=0;
  wire out_valid_full, out_valid_compact;
  reg out_ready=1;
  wire signed [31:0] out_grad_full, out_grad_compact;
  wire [3:0] out_idx_full, out_idx_compact;
  wire out_last_full, out_last_compact;
  integer i,j;
  integer count;
  maxpool_backward #(.GRAD_W(32),.STORE_W(32),.MAP_W(4),.MAP_H(4)) full (
    .clk(clk),.rst_n(rst_n),.in_valid(in_valid),.in_ready(in_ready_full),
    .in_grad(in_grad),.in_argmax(in_argmax),.out_valid(out_valid_full),
    .out_ready(out_ready),.out_grad(out_grad_full),.out_index(out_idx_full),.out_last(out_last_full)
  );
  maxpool_backward #(.GRAD_W(32),.STORE_W(9),.MAP_W(4),.MAP_H(4)) compact (
    .clk(clk),.rst_n(rst_n),.in_valid(in_valid),.in_ready(in_ready_compact),
    .in_grad(in_grad),.in_argmax(in_argmax),.out_valid(out_valid_compact),
    .out_ready(out_ready),.out_grad(out_grad_compact),.out_index(out_idx_compact),.out_last(out_last_compact)
  );
  task automatic compare;
    begin
      if(in_ready_full !== in_ready_compact || out_valid_full !== out_valid_compact ||
         out_grad_full !== out_grad_compact || out_idx_full !== out_idx_compact ||
         out_last_full !== out_last_compact)
        $fatal(1,"Compact MaxPool mismatch at count=%0d: out %0d/%0d", count, out_grad_full, out_grad_compact);
    end
  endtask
  initial begin
    count=0;
    repeat(4) @(negedge clk);
    rst_n=1;
    for(j=0;j<3;j=j+1) begin
      for(i=0;i<4;i=i+1) begin
        @(negedge clk);
        in_valid=1;
        in_argmax=(i+j)%4;
        case((i+j)%6)
          0: in_grad=-255;
          1: in_grad=255;
          2: in_grad=0;
          3: in_grad=-1;
          4: in_grad=127;
          5: in_grad=-128;
        endcase
        compare();
      end
      @(negedge clk); in_valid=0;
      for(i=0;i<16;i=i+1) begin
        compare(); count=count+1;
        @(negedge clk);
      end
      compare();
    end
    $display("STAGE17 MAXPOOL 9-BIT GRADIENT STORAGE: ALL CHECKS PASSED");
    $finish;
  end
endmodule
