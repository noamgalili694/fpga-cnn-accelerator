`timescale 1ns/1ps
module cnn_v11_weight_update_unit_tb;
    reg clk=0;
    always #10 clk=~clk;
    reg rst_n=0,start=0,needed=0;
    reg conv_update_enable=1;
    wire [12:0] fi;
    wire signed [7:0] oldfc,newfc;
    wire signed [31:0] gf;
    wire fw;
    wire [3:0] bi;
    wire signed [31:0] oldb,newb;
    wire signed [1:0] delta;
    wire bw;
    wire [5:0] gi;
    wire signed [63:0] cg;
    wire [3:0] tap;
    wire signed [31:0] conv_old;
    wire signed [7:0] conv_new;
    wire [3:0] cbegin,cwrite,ccommit;
    wire busy,done,error;
    wire [31:0] cycles;
    reg [3:0] ready=4'hf;
    integer fc_writes=0, bias_writes=0,conv_writes=0,commits=0;
    assign oldfc = fi==0 ? 8'sd127 : fi==1 ? 8'sh80 : 8'sd0;
    assign gf = fi==0 ? -32'sd1 : fi==1 ? 32'sd1 : fi==2 ? 32'sd5 : fi==3 ? -32'sd5 : 32'sd0;
    assign oldb=bi==0 ? -32'sd2 : bi==1 ? 32'sd3 : 32'sd0;
    assign delta=bi==0 ? 2'sd1 : bi==1 ? -2'sd1 : 2'sd0;
    assign cg=gi%2==0 ? 64'sd5 : -64'sd5;
    assign conv_old=32'sd0;
    cnn_v11_weight_update_serial dut (
        .clk(clk),.rst_n(rst_n),.start(start),.update_needed(needed),
        .conv_update_enable(conv_update_enable),
        .fc_index(fi),.fc_old(oldfc),.fc_grad(gf),.fc_write(fw),.fc_new(newfc),
        .bias_index(bi),.bias_old(oldb),.bias_delta(delta),
        .bias_write(bw),.bias_new(newb),.conv_grad_index(gi),.conv_grad(cg),
        .conv_weight_index(tap),.conv_old_packed(conv_old),.conv_new(conv_new),
        .conv_begin(cbegin),.conv_begin_ready(ready),
        .conv_write(cwrite),.conv_write_ready(ready),
        .conv_commit(ccommit),.conv_commit_ready(ready),
        .busy(busy),.done(done),.error(error),.cycles(cycles)
    );
    always @(posedge clk) if(rst_n) begin
        if(fw) begin
            fc_writes=fc_writes+1;
            if((fi==0 && newfc!==8'sd127) || (fi==1 && newfc!==8'sh80) ||
               (fi==2 && newfc!==-8'sd1) || (fi==3 && newfc!==8'sd1))
                $fatal(1,"FC signed saturated step mismatch at index=%0d",fi);
        end
        if(bw) begin
            bias_writes=bias_writes+1;
            if((bi==0 && newb!==-32'sd3) || (bi==1 && newb!==32'sd4))
                $fatal(1,"Bias sign step mismatch index=%0d",bi);
        end
        if(cwrite!=0) begin
            conv_writes=conv_writes+1;
            if(conv_new!==((gi%2==0)? -8'sd1 : 8'sd1))
                $fatal(1,"Conv sign step mismatch index=%0d",gi);
        end
        if(ccommit!=0)commits=commits+1;
    end
    task automatic trigger(input bit update);
        begin
            @(negedge clk);needed=update;start=1;
            @(negedge clk);start=0;
        end
    endtask
    integer t;
    initial begin
        repeat(5) @(negedge clk);rst_n=1;
        trigger(0);
        t=0;
        while(!done && t<30)begin @(negedge clk); t=t+1;end
        if(!done || busy || error || fc_writes || bias_writes || conv_writes)
            $fatal(1,"No-update must finish without writes");
        $display("[STAGE5 NO-UPDATE] all banks unchanged PASS");
        trigger(1);
        t=0;
        while(!done && t<9000)begin @(negedge clk); t=t+1;end
        if(!done || busy || error || fc_writes!=4 || bias_writes!=2 || conv_writes!=36 || commits!=4)
            $fatal(1,"Unexpected updates fc=%0d bias=%0d conv=%0d commits=%0d err=%b",fc_writes,bias_writes,conv_writes,commits,error);
        $display("[STAGE5 UNIT] signed saturation, no-update, 6760 FC scan, 10 biases, 4 kernel commits PASS");
        $display("CNN V11 STAGE5 WEIGHT UPDATE UNIT: ALL CHECKS PASSED");
        // Repeat with frozen Conv. FC/bias writes still run, Conv commits must not.
        conv_update_enable=0;
        fc_writes=0;bias_writes=0;conv_writes=0;commits=0;
        trigger(1);
        t=0;
        while(!done && t<9000)begin @(negedge clk);t=t+1;end
        if(!done || busy || error || fc_writes!=4 || bias_writes!=2 || conv_writes!=0 || commits!=0)
            $fatal(1,"Stage14 FC-only updater wrong counts fc=%0d bias=%0d conv=%0d commits=%0d",fc_writes,bias_writes,conv_writes,commits);
        $display("[S14 UNIT] FC-only updates FC+bias and skips all Conv commits PASS");
        $display("CNN V11 STAGE14 FC FREEZE WEIGHT UPDATE UNIT: ALL CHECKS PASSED");
        $finish;
    end
endmodule
