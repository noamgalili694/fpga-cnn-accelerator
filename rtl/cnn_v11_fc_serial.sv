`timescale 1ns/1ps
// Stage2: one signed multiplier and 48-bit accumulator, time-multiplexed
// across 676 features x 10 output classes. Weight RAM: 6760 x signed INT8.
// No classification/training in Python: Python provides only a golden oracle.
// start must pulse once after feature memory for a frame is complete.
module cnn_v11_fc_serial #(
    parameter integer FEATURES = 676,
    parameter integer CLASSES = 10,
    parameter integer NUM_WEIGHTS = FEATURES*CLASSES,
    parameter integer SYNC_FEATURE_INPUT = 0 // 1: read-ahead address for single-cycle M10K q
) (
    input wire clk, input wire rst_n,
    input wire start,
    output wire [9:0] feature_index,
    input wire signed [23:0] feature_data,
    input wire weight_wr_en,
    input wire [12:0] weight_wr_index,
    input wire [7:0] weight_wr_data,
    input wire bias_wr_en,
    input wire [3:0] bias_wr_index,
    input wire [31:0] bias_wr_data,
    // Read-only second weight port for on-FPGA backpropagation.
    input wire [12:0] backward_weight_index,
    output wire signed [7:0] backward_weight_data,
    input wire train_weight_wr_en,
    input wire [12:0] train_weight_wr_index,
    input wire signed [7:0] train_weight_wr_data,
    input wire train_bias_wr_en,
    input wire [3:0] train_bias_wr_index,
    input wire signed [31:0] train_bias_wr_data,
    input wire [3:0] train_bias_rd_index,
    output wire signed [31:0] train_bias_rd_data,
    input wire [3:0] score_rd_index,
    output wire signed [47:0] score_rd_data,
    output reg [3:0] predicted_digit,
    output reg busy, output reg done, output reg error,
    output reg [31:0] mac_cycles
);
    reg signed [31:0] bias_mem [0:CLASSES-1];
    reg signed [47:0] scores [0:CLASSES-1];
    reg [9:0] feat_idx;
    reg [3:0] cls_idx;
    reg [12:0] linear_idx;
    reg signed [47:0] accum;
    reg [1:0] state;
    localparam [1:0] ST_IDLE=0, ST_MAC=1,
                     ST_ARGMAX_FETCH=2, ST_ARGMAX_COMPARE=3;
    // OPT1: ONE synchronous read port + ONE synchronous write port.
    // Forward and Backward/host access are mutually exclusive by controller.
    // No asynchronous index of weight_mem is permitted: Cyclone V M10K.
    (* ramstyle = "M10K" *) reg signed [7:0] weight_mem [0:NUM_WEIGHTS-1];
    reg signed [7:0] weight_read_q;
    wire [12:0] next_linear_idx = (linear_idx == NUM_WEIGHTS-1) ? 13'd0 : (linear_idx + 13'd1);
    // On the starting edge, prefetch W[0]. During MAC[n], prefetch W[n+1].
    // Outside MAC, read the externally requested weight for BP/update/CSR.
    wire [12:0] ram_read_idx = (state == ST_MAC) ? next_linear_idx :
                               ((state == ST_IDLE && start) ? 13'd0 : backward_weight_index);
    wire write_train_ok = rst_n && train_weight_wr_en && !busy && train_weight_wr_index < NUM_WEIGHTS;
    wire write_host_ok = rst_n && !train_weight_wr_en && weight_wr_en && !busy && weight_wr_index < NUM_WEIGHTS;
    wire ram_wr_en = write_train_ok || write_host_ok;
    wire [12:0] ram_wr_addr = write_train_ok ? train_weight_wr_index : weight_wr_index;
    wire signed [7:0] ram_wr_data = write_train_ok ? train_weight_wr_data : $signed(weight_wr_data);
    always @(posedge clk) begin
        weight_read_q <= weight_mem[ram_read_idx];
        if (ram_wr_en) weight_mem[ram_wr_addr] <= ram_wr_data;
    end

    // A feature RAM with a registered read has its value for index N ready
    // on the NEXT rising edge. The MAC consumes index N while prefetching N+1.
    // At the last feature in each class, prefetch index zero for the next class.
    // At start (even after a previous run left feat_idx=675), prefetch zero.
    wire [9:0] lookahead_idx = (feat_idx==FEATURES-1) ? 10'd0 : (feat_idx+10'd1);
    assign feature_index = SYNC_FEATURE_INPUT ?
        ((state==ST_IDLE && start) ? 10'd0 :
         ((state==ST_MAC) ? lookahead_idx : feat_idx)) : feat_idx;
    assign backward_weight_data=(backward_weight_index<NUM_WEIGHTS)?weight_read_q:8'sd0;
    assign train_bias_rd_data=(train_bias_rd_index<CLASSES)?bias_mem[train_bias_rd_index]:32'sd0;
    assign score_rd_data=(score_rd_index<CLASSES)?scores[score_rd_index]:48'sd0;
    wire signed [31:0] product=$signed(feature_data)*$signed(weight_read_q);
    wire signed [47:0] sum_next=accum + {{16{product[31]}},product};
    wire signed [47:0] bias_extended={{16{bias_mem[cls_idx][31]}},bias_mem[cls_idx]};
    // TIMING OPT: split the 10-class argmax into registered fetch and compare.
    // Previous RTL chained CLASSES-1 signed 48-bit comparators in ONE clock.
    // This engine uses at most one score-word mux OR one signed comparator
    // between registers per cycle. Equal scores retain the lower class index.
    reg signed [47:0] argmax_best_score;
    reg signed [47:0] argmax_candidate_score;
    reg [3:0] argmax_best_digit;
    reg [3:0] argmax_scan_idx;
    wire argmax_candidate_wins = argmax_candidate_score > argmax_best_score;
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state<=ST_IDLE; busy<=0;done<=0;error<=0;
            feat_idx<=0;cls_idx<=0;linear_idx<=0;accum<=0;
            predicted_digit<=0;mac_cycles<=0;
            argmax_best_score<=0;argmax_candidate_score<=0;
            argmax_best_digit<=0;argmax_scan_idx<=0;
            for(integer k=0;k<CLASSES;k=k+1) begin bias_mem[k]<=0;scores[k]<=0;end
            // Deliberately no reset on weight_mem to retain RAM inference;
            // every weight must be initialized before the first RUN.
        end else begin
            if(train_weight_wr_en) begin
                if(busy || train_weight_wr_index>=NUM_WEIGHTS) error<=1'b1;
                // Actual write is performed in the single RAM write process above.
            end else if(weight_wr_en) begin
                if(busy || weight_wr_index>=NUM_WEIGHTS) error<=1'b1;
                // Actual write is performed in the single RAM write process above.
            end
            if(train_bias_wr_en) begin
                if(busy || train_bias_wr_index>=CLASSES) error<=1'b1;
                else bias_mem[train_bias_wr_index]<=train_bias_wr_data;
            end else if(bias_wr_en) begin
                if(busy || bias_wr_index>=CLASSES) error<=1'b1;
                else bias_mem[bias_wr_index]<=bias_wr_data;
            end
            if(start && state!=ST_IDLE) error<=1'b1;
            case(state)
                ST_IDLE: if(start) begin
                    busy<=1'b1;done<=1'b0;
                    accum<=0;feat_idx<=0;cls_idx<=0;linear_idx<=0;
                    mac_cycles<=0;state<=ST_MAC;
                end
                ST_MAC: begin
                    mac_cycles<=mac_cycles+1'b1;
                    if(feat_idx==FEATURES-1) begin
                        scores[cls_idx]<=sum_next+bias_extended;
                        if(cls_idx==CLASSES-1) begin
                            // All classes have been scored. scores[0] is
                            // already stable because the final class is last.
                            argmax_best_score<=scores[0];
                            argmax_best_digit<=4'd0;
                            argmax_scan_idx<=4'd1;
                            state<=ST_ARGMAX_FETCH;
                        end else begin
                            cls_idx<=cls_idx+1'b1;
                            feat_idx<=0;
                            linear_idx<=linear_idx+1'b1;
                            accum<=0;
                        end
                    end else begin
                        feat_idx<=feat_idx+1'b1;
                        linear_idx<=linear_idx+1'b1;
                        accum<=sum_next;
                    end
                end
                ST_ARGMAX_FETCH: begin
                    // RAM/MAC scores are held stable while busy remains set.
                    // Register candidate to isolate score mux from comparator.
                    argmax_candidate_score<=scores[argmax_scan_idx];
                    state<=ST_ARGMAX_COMPARE;
                end
                ST_ARGMAX_COMPARE: begin
                    if (argmax_candidate_wins) begin
                        argmax_best_score<=argmax_candidate_score;
                        argmax_best_digit<=argmax_scan_idx;
                    end
                    if (argmax_scan_idx==CLASSES-1) begin
                        // Use current comparison, not the previous best_digit
                        // (nonblocking updates only take effect after edge).
                        predicted_digit<=argmax_candidate_wins ?
                                         argmax_scan_idx : argmax_best_digit;
                        busy<=1'b0;done<=1'b1;
                        state<=ST_IDLE;
                    end else begin
                        argmax_scan_idx<=argmax_scan_idx+1'b1;
                        state<=ST_ARGMAX_FETCH;
                    end
                end
                default: state<=ST_IDLE;
            endcase
        end
    end
endmodule
