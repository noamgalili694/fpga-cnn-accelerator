`timescale 1ns/1ps
// OPT3 functional unit: 169 pooled gradients -> 676 conv gradients,
// including non-zero values at every argmax quadrant, using 26x26 map.
module maxpool_backward_compact_unit_tb;
    reg clk=0; always #5 clk=~clk;
    reg rst_n=0,in_valid=0,out_ready=1;
    reg signed [31:0] in_grad=0;
    reg [1:0] in_argmax=0;
    wire in_ready,out_valid,out_last;
    wire signed [31:0] out_grad;
    wire [9:0] out_index;
    reg signed [31:0] expected [0:675];
    integer i,j,row,col,tile,quad;
    maxpool_backward #(.GRAD_W(32),.MAP_W(26),.MAP_H(26)) dut(
        .clk(clk),.rst_n(rst_n),.in_valid(in_valid),.in_ready(in_ready),
        .in_grad(in_grad),.in_argmax(in_argmax),.out_valid(out_valid),
        .out_ready(out_ready),.out_grad(out_grad),.out_index(out_index),.out_last(out_last));
    initial begin
        for(i=0;i<676;i=i+1)expected[i]=0;
        repeat(3) @(negedge clk);rst_n=1;
        for(i=0;i<169;i=i+1)begin
            row=2*(i/13);col=2*(i%13);quad=i%4;
            expected[(row+(quad/2))*26+col+(quad%2)]=(i%19)-9;
            @(negedge clk);in_valid=1;in_grad=(i%19)-9;in_argmax=quad;
            if(!in_ready)$fatal(1,"Input stalled unexpectedly tile=%0d",i);
        end
        // Last tile accepted on next rising edge.
        @(posedge clk);
        @(negedge clk);in_valid=0;
        // Stage22 may register the first output. Wait for the first valid
        // with a strict bound, then require all 676 outputs on consecutive
        // cycles (out_ready is tied high in this unit test).
        begin : wait_first_output
            integer wait_cycles;
            wait_cycles = 0;
            while (out_valid !== 1'b1 && wait_cycles < 8) begin
                @(negedge clk);
                wait_cycles = wait_cycles + 1;
            end
            if (out_valid !== 1'b1)
                $fatal(1, "MaxPool compact timeout waiting first out_valid");
        end
        for(j=0;j<676;j=j+1)begin
            if(!out_valid || out_index!==j || out_grad!==expected[j] || out_last!==(j==675))
                $fatal(1,"MaxPool compact mismatch idx=%0d got=%0d exp=%0d valid=%b",j,out_grad,expected[j],out_valid);
            @(negedge clk);
        end
        if(out_valid)$fatal(1,"MaxPool output didn't terminate");
        $display("STAGE17 OPT3 COMPACT MAXPOOL UNIT: ALL CHECKS PASSED");
        $finish;
    end
endmodule
