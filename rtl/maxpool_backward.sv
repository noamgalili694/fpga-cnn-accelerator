`timescale 1ns/1ps
// Stage22: compact maxpool backward with registered tile index and
// optional one-entry output pipeline. For Stage17 use PIPELINE_OUTPUT=1.
// STREAM semantics: in_valid/in_ready and out_valid/out_ready. No data
// is consumed or emitted without a ready/valid handshake. Last output
// is drained before accepting the next frame (no mask/frame overlap).
module maxpool_backward #(
    parameter integer GRAD_W=32,
    parameter integer STORE_W=GRAD_W,
    parameter integer MAP_W=4,
    parameter integer MAP_H=4,
    parameter integer PIPELINE_OUTPUT=1
)(
    input wire clk, input wire rst_n,
    input wire in_valid, output wire in_ready,
    input wire signed [GRAD_W-1:0] in_grad,
    input wire [1:0] in_argmax,
    output wire out_valid, input wire out_ready,
    output wire signed [GRAD_W-1:0] out_grad,
    output wire [((MAP_W*MAP_H<=2)?1:$clog2(MAP_W*MAP_H))-1:0] out_index,
    output wire out_last
);
    localparam integer MAP_N=MAP_W*MAP_H;
    localparam integer POOL_W=MAP_W/2;
    localparam integer POOL_N=MAP_N/4;
    localparam integer IN_W=(POOL_N<=2)?1:$clog2(POOL_N);
    localparam integer OUT_W=(MAP_N<=2)?1:$clog2(MAP_N);
    localparam integer ROW_W=(MAP_H<=2)?1:$clog2(MAP_H);
    localparam integer COL_W=(MAP_W<=2)?1:$clog2(MAP_W);
    localparam [1:0] COLLECT=2'd0, EMIT=2'd1, DRAIN=2'd2;

    reg [1:0] state;
    reg [IN_W-1:0] pool_index;
    reg [OUT_W-1:0] emit_index;
    reg [ROW_W-1:0] emit_row;
    reg [COL_W-1:0] emit_col;
    // Registered tile address: no (emit_row>>1)*POOL_W in the datapath.
    reg [IN_W-1:0] emit_tile_idx_q;
    reg signed [STORE_W-1:0] pooled_grad [0:POOL_N-1];
    reg [1:0] pooled_argmax [0:POOL_N-1];

    wire [1:0] emit_quad={emit_row[0],emit_col[0]};
    wire selected=(pooled_argmax[emit_tile_idx_q]==emit_quad);
    wire signed [GRAD_W-1:0] expanded_grad =
        {{(GRAD_W-STORE_W){pooled_grad[emit_tile_idx_q][STORE_W-1]}},
          pooled_grad[emit_tile_idx_q]};
    wire signed [GRAD_W-1:0] emit_grad = selected ? expanded_grad : {GRAD_W{1'b0}};
    wire emit_last=(emit_index==MAP_N-1);
    wire emit_advance;

    assign in_ready=rst_n && (state==COLLECT);

    generate if (PIPELINE_OUTPUT != 0) begin : GEN_PIPE
        reg valid_q;
        reg signed [GRAD_W-1:0] grad_q;
        reg [OUT_W-1:0] index_q;
        reg last_q;
        wire slot_ready = !valid_q || out_ready;
        assign emit_advance = rst_n && (state==EMIT) && slot_ready;
        assign out_valid = rst_n && valid_q;
        assign out_grad = grad_q;
        assign out_index = index_q;
        assign out_last = last_q;
        always @(posedge clk or negedge rst_n) begin
            if (!rst_n) begin
                valid_q<=1'b0;
                grad_q<={GRAD_W{1'b0}};
                index_q<={OUT_W{1'b0}};
                last_q<=1'b0;
            end else if (emit_advance) begin
                // Capture next item while previous item is consumed, if any.
                valid_q<=1'b1;
                grad_q<=emit_grad;
                index_q<=emit_index;
                last_q<=emit_last;
            end else if (out_valid && out_ready) begin
                valid_q<=1'b0;
            end
        end
    end else begin : GEN_BYPASS
        assign emit_advance = rst_n && (state==EMIT) && out_ready;
        assign out_valid = rst_n && (state==EMIT);
        assign out_grad = (state==EMIT) ? emit_grad : {GRAD_W{1'b0}};
        assign out_index = emit_index;
        assign out_last = emit_last;
    end endgenerate

    initial begin
        if(GRAD_W<2 || STORE_W<2 || STORE_W>GRAD_W ||
           MAP_W<2 || MAP_H<2 || (MAP_W%2)!=0 || (MAP_H%2)!=0)
            $error("maxpool_backward: invalid dimensions or widths");
    end

    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state<=COLLECT;
            pool_index<=0;
            emit_index<=0;
            emit_row<=0;
            emit_col<=0;
            emit_tile_idx_q<=0;
        end else if(state==COLLECT) begin
            if(in_valid && in_ready) begin
                pooled_grad[pool_index]<=in_grad[STORE_W-1:0];
                pooled_argmax[pool_index]<=in_argmax;
                if(pool_index==POOL_N-1) begin
                    pool_index<=0;
                    emit_index<=0;
                    emit_row<=0;
                    emit_col<=0;
                    emit_tile_idx_q<=0;
                    state<=EMIT;
                end else pool_index<=pool_index+1'b1;
            end
        end else if (state==EMIT && emit_advance) begin
            if (emit_last) begin
                emit_index<=0;
                emit_row<=0;
                emit_col<=0;
                emit_tile_idx_q<=0;
                // Pipeline must finish emitting LAST before next frame COLLECT.
                if (PIPELINE_OUTPUT != 0) state<=DRAIN;
                else state<=COLLECT;
            end else begin
                emit_index<=emit_index+1'b1;
                if (emit_col==MAP_W-1) begin
                    emit_col<=0;
                    emit_row<=emit_row+1'b1;
                    if (emit_row[0]==1'b0)
                        // Even row -> odd row: rewind to first tile of same row-pair.
                        emit_tile_idx_q<=emit_tile_idx_q-IN_W'(POOL_W-1);
                    else
                        // Odd row -> next even row: advance to next pooled row.
                        emit_tile_idx_q<=emit_tile_idx_q+1'b1;
                end else begin
                    emit_col<=emit_col+1'b1;
                    // Each pair of conv columns maps to one pooled column.
                    if (emit_col[0])
                        emit_tile_idx_q<=emit_tile_idx_q+1'b1;
                end
            end
        end else if(state==DRAIN && out_valid && out_ready) begin
            state<=COLLECT;
        end
    end
endmodule
