`timescale 1ns/1ps
// V11 Stage5: synthesizable, on-chip INT8 sign-step SGD with saturated weights.
// One FC weight is updated per cycle using existing FC RAM and Stage3 dW RAM.
// Then update 10 signed-32 biases and four 3x3 convolution kernels through
// their existing Begin -> 9 Writes -> Commit weight_bank protocol.
// No host-written learned weights, and no testbench force, are used.
module cnn_v11_weight_update_serial #(
    parameter integer SYNC_FC_READ=0 // 1: one-clock single-port RAM read
) (
    input  wire clk, input wire rst_n,
    input  wire start, input wire update_needed,
    input  wire conv_update_enable, // Stage14: freeze Conv bank commits when 0
    output wire [12:0] fc_index,
    input  wire signed [7:0]  fc_old,
    input  wire signed [31:0] fc_grad,
    output wire fc_write,
    output wire signed [7:0] fc_new,
    output wire [3:0] bias_index,
    input  wire signed [31:0] bias_old,
    input  wire signed [1:0] bias_delta,
    output wire bias_write,
    output wire signed [31:0] bias_new,
    output wire [5:0] conv_grad_index,
    input  wire signed [63:0] conv_grad,
    output wire [3:0] conv_weight_index,
    input  wire signed [31:0] conv_old_packed,
    output wire signed [7:0] conv_new,
    output wire [3:0] conv_begin,
    input  wire [3:0] conv_begin_ready,
    output wire [3:0] conv_write,
    input  wire [3:0] conv_write_ready,
    output wire [3:0] conv_commit,
    input  wire [3:0] conv_commit_ready,
    output reg busy, output reg done, output reg error,
    output reg [31:0] cycles
);
    localparam [2:0] S_IDLE=0, S_FC=1, S_BIAS=2,
                     S_KBEGIN=3, S_KWRITE=4, S_KCOMMIT=5, S_FINISH=6,
                     S_FC_WAIT=7;
    reg [2:0] state;
    reg [12:0] fi;
    reg [3:0] bi;
    reg [1:0] lane;
    reg [3:0] tap;
    wire [3:0] lane_mask=4'b0001 << lane;
    assign fc_index=fi;
    assign bias_index=bi;
    assign conv_weight_index=tap;
    assign conv_grad_index=6'(lane*9+tap);
    wire signed [7:0] conv_old=$signed(conv_old_packed[lane*8 +:8]);
    function automatic signed [7:0] sign_step8;
        input signed [7:0] old_value;
        input signed [63:0] gradient;
        begin
            sign_step8=old_value;
            if(gradient>0 && old_value!=8'sh80)
                sign_step8=old_value-8'sd1;
            else if(gradient<0 && old_value!=8'sd127)
                sign_step8=old_value+8'sd1;
        end
    endfunction
    function automatic signed [31:0] bias_step;
        input signed [31:0] old_value;
        input signed [1:0] delta;
        begin
            bias_step=old_value;
            if(delta>0 && old_value!=32'sh80000000)
                bias_step=old_value-32'sd1;
            else if(delta<0 && old_value!=32'sh7fffffff)
                bias_step=old_value+32'sd1;
        end
    endfunction
    assign fc_new=sign_step8(fc_old,{{32{fc_grad[31]}},fc_grad});
    assign bias_new=bias_step(bias_old,bias_delta);
    assign conv_new=sign_step8(conv_old,conv_grad);
    assign fc_write=(state==S_FC) && (fc_grad!=0);
    assign bias_write=(state==S_BIAS) && (bias_delta!=0);
    assign conv_begin=(state==S_KBEGIN) ? lane_mask : 4'b0;
    assign conv_write=(state==S_KWRITE) ? lane_mask : 4'b0;
    assign conv_commit=(state==S_KCOMMIT) ? lane_mask : 4'b0;
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state<=S_IDLE;fi<=0;bi<=0;lane<=0;tap<=0;
            busy<=0;done<=0;error<=0;cycles<=0;
        end else begin
            if(start && state!=S_IDLE)error<=1'b1;
            if(busy)cycles<=cycles+1'b1;
            case(state)
                S_IDLE: if(start) begin
                    done<=0;error<=0;cycles<=0;
                    fi<=0;bi<=0;lane<=0;tap<=0;
                    busy<=1'b1;
                    state<=update_needed ? (SYNC_FC_READ ? S_FC_WAIT : S_FC) : S_FINISH;
                end
                S_FC_WAIT: state<=S_FC; // latch weight_mem[fi] on clock edge
                S_FC: if(fi==13'd6759) begin
                    fi<=0;bi<=0;state<=S_BIAS;
                end else begin
                    fi<=fi+1'b1;
                    state<=SYNC_FC_READ ? S_FC_WAIT : S_FC;
                end
                S_BIAS: if(bi==4'd9) begin
                    bi<=0;lane<=0;tap<=0;
                    state<=conv_update_enable ? S_KBEGIN : S_FINISH;
                end else bi<=bi+1'b1;
                S_KBEGIN: if((conv_begin_ready & lane_mask)!=0)
                    state<=S_KWRITE;
                S_KWRITE: if((conv_write_ready & lane_mask)!=0) begin
                    if(tap==4'd8)state<=S_KCOMMIT;
                    else tap<=tap+1'b1;
                end
                S_KCOMMIT: if((conv_commit_ready & lane_mask)!=0) begin
                    if(lane==2'd3)state<=S_FINISH;
                    else begin
                        lane<=lane+1'b1;tap<=0;state<=S_KBEGIN;
                    end
                end
                S_FINISH: begin
                    busy<=0;done<=1;state<=S_IDLE;
                end
                default:begin state<=S_IDLE;busy<=0;error<=1;end
            endcase
        end
    end
endmodule
