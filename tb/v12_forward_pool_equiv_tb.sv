`timescale 1ns/1ps
module v12_forward_pool_equiv_one #(
  parameter integer MAP_W=26, MAP_H=26, ID=26, FRAMES=2
)(input wire clk, input wire rst_n, output reg finished);
    localparam integer PIXELS=MAP_W*MAP_H*FRAMES;
    localparam integer OUTPUTS=PIXELS/4;
    reg in_valid, out_ready;
    reg signed [23:0] in_data;
    wire old_in_ready,new_in_ready;
    wire old_valid,new_valid;
    wire signed [23:0] old_data,new_data;
    wire [1:0] old_arg,new_arg;
    wire old_last,new_last;
    integer sent,received,cycle_id;

    cnn_maxpool2x2_stream_v11_reference #(.MAP_W(MAP_W),.MAP_H(MAP_H)) reference (
        .clk(clk),.rst_n(rst_n),.in_valid(in_valid),.in_ready(old_in_ready),
        .in_data(in_data),.out_valid(old_valid),.out_ready(out_ready),
        .out_data(old_data),.out_argmax(old_arg),.out_last(old_last));
    cnn_maxpool2x2_stream #(.MAP_W(MAP_W),.MAP_H(MAP_H)) dut (
        .clk(clk),.rst_n(rst_n),.in_valid(in_valid),.in_ready(new_in_ready),
        .in_data(in_data),.out_valid(new_valid),.out_ready(out_ready),
        .out_data(new_data),.out_argmax(new_arg),.out_last(new_last));

    // Includes signed extremes, ties, zero and alternating sign values.
    function signed [23:0] pixel(input integer idx);
       integer val;
       begin
         val=((idx*31 + (idx/7)*17 + ID*41) % 701) - 350;
         if ((idx%23)<4) val=17;
         if (idx%53==0) val=-8388608;
         if (idx%89==0) val=8388607;
         pixel=val;
       end
    endfunction
    initial begin
        in_valid=0;out_ready=0;in_data=0;
        sent=0;received=0;cycle_id=0;finished=0;
    end
    always @(negedge clk) begin
        if(!rst_n)begin in_valid=0;out_ready=0;in_data=0;end
        else if(!finished) begin
            out_ready= (cycle_id%11 >=3) && (cycle_id%17 !=0);
            in_valid=(sent<PIXELS) && (cycle_id%7!=2) && (cycle_id%19!=4);
            in_data=pixel(sent);
        end
    end
    always @(posedge clk) if(rst_n && !finished) begin
        cycle_id=cycle_id+1;
        if(old_in_ready !== new_in_ready)
            $fatal(1,"V12 POOL ID=%0d ready mismatch cycle=%0d",ID,cycle_id);
        if(old_valid !== new_valid)
            $fatal(1,"V12 POOL ID=%0d valid mismatch cycle=%0d",ID,cycle_id);
        if(old_valid) begin
            if(old_data !== new_data || old_arg !== new_arg || old_last !== new_last)
                $fatal(1,"V12 POOL ID=%0d data mismatch out=%0d old=%0d new=%0d arg=%0d/%0d last=%0b/%0b",
                  ID,received,$signed(old_data),$signed(new_data),old_arg,new_arg,old_last,new_last);
        end
        if(in_valid && old_in_ready) sent=sent+1;
        if(old_valid && out_ready)begin
            if(old_last !== ((received% (MAP_W*MAP_H/4))==MAP_W*MAP_H/4-1))
                $fatal(1,"V12 POOL ID=%0d last misaligned recv=%0d",ID,received);
            received=received+1;
        end
        if(received==OUTPUTS && sent==PIXELS) begin
            finished=1;
            $display("V12 FORWARD POOL EQUIV PASS ID=%0d frames=%0d outputs=%0d",ID,FRAMES,received);
        end
        if(cycle_id>PIXELS*10+100)
            $fatal(1,"V12 POOL ID=%0d timeout sent=%0d recv=%0d",ID,sent,received);
    end
endmodule
module v12_forward_pool_equiv_tb;
  reg clk=0,rst_n=0;
  wire f1,f2;
  always #5 clk=~clk;
  v12_forward_pool_equiv_one #(.MAP_W(26),.MAP_H(26),.ID(26)) a(clk,rst_n,f1);
  v12_forward_pool_equiv_one #(.MAP_W(4),.MAP_H(6),.ID(4)) b(clk,rst_n,f2);
  initial begin
      repeat(5) @(negedge clk); rst_n=1;
      wait(f1 && f2);
      $display("V12 FORWARD MAXPOOL: ALL CHECKS PASSED");
      $finish;
  end
endmodule
