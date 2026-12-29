`timescale 1ns/1ps
// V12 area-oriented FC engine: interleaved two M10K banks, shared MAC datapaths.
// Default LANES=2 processes 10 classes in five groups of two.
// MAC operations: FEATURES*(CLASSES/LANES) = 3380 cycles for 676x10.
// Preserves Avalon weight index layout, synchronous readback and training.
// A distinct SAVE cycle per group avoids multiplier+MAC+bias on one path.
// EXPERIMENTAL: requires ModelSim full Golden and Quartus fitter signoff.
module cnn_v12_fc_parallel #(
    parameter integer FEATURES = 676,
    parameter integer CLASSES = 10,
    parameter integer NUM_WEIGHTS = FEATURES*CLASSES,
    parameter integer SYNC_FEATURE_INPUT = 1,
    parameter integer LANES = 2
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
    localparam integer GROUPS = CLASSES/LANES;
    localparam integer BANK_DEPTH = FEATURES*GROUPS;
    localparam integer RW = (BANK_DEPTH<=2) ? 1 : $clog2(BANK_DEPTH);
    localparam [2:0] ST_IDLE=3'd0, ST_MAC=3'd1, ST_SAVE=3'd2,
                     ST_ARG_INIT=3'd3, ST_ARG_FETCH=3'd4,
                     ST_ARG_COMPARE=3'd5;
    reg [2:0] state;
    reg [9:0] feat_idx;
    reg [3:0] group_idx;
    reg [RW-1:0] group_base;
    reg signed [47:0] lane_accum [0:LANES-1];
    reg signed [47:0] scores [0:CLASSES-1];
    reg signed [31:0] bias_mem [0:CLASSES-1];
    reg signed [47:0] argmax_best_score, argmax_candidate_score;
    reg [3:0] argmax_best_digit, argmax_scan_idx;

    reg [3:0] ext_read_bank, ext_wr_bank;
    reg [RW-1:0] ext_read_row, ext_wr_row;
    wire [12:0] ram_wr_addr = train_weight_wr_en ?
        train_weight_wr_index : weight_wr_index;
    wire signed [7:0] ram_wr_data = train_weight_wr_en ?
        train_weight_wr_data : $signed(weight_wr_data);
    wire ram_wr_valid = rst_n && !busy &&
       (train_weight_wr_en || (!train_weight_wr_en && weight_wr_en)) &&
       (ram_wr_addr < NUM_WEIGHTS);

    // Decode CSR index without division hardware (all constants elaborated).
    always @* begin
        ext_read_bank=4'd0; ext_read_row={RW{1'b0}};
        ext_wr_bank=4'd0; ext_wr_row={RW{1'b0}};
        for (integer c=0;c<CLASSES;c=c+1) begin
            if (backward_weight_index >= c*FEATURES &&
                backward_weight_index < (c+1)*FEATURES) begin
                ext_read_bank=c%LANES;
                ext_read_row=(c/LANES)*FEATURES +
                             (backward_weight_index-c*FEATURES);
            end
            if (ram_wr_addr >= c*FEATURES &&
                ram_wr_addr < (c+1)*FEATURES) begin
                ext_wr_bank=c%LANES;
                ext_wr_row=(c/LANES)*FEATURES +
                           (ram_wr_addr-c*FEATURES);
            end
        end
    end

    wire [9:0] lookahead_idx =
        (feat_idx==FEATURES-1) ? 10'd0 : feat_idx + 10'd1;
    // The feature input is single-port synchronous. The last MAC cycle and
    // SAVE cycle both request feature[0], for the next class-pair.
    assign feature_index = SYNC_FEATURE_INPUT ?
        (((state==ST_IDLE) && start) ? 10'd0 :
         ((state==ST_MAC) ? lookahead_idx :
          ((state==ST_SAVE) ? 10'd0 : feat_idx))) : feat_idx;

    // Bank layout: bank 0 holds classes 0,2,4,6,8; bank 1 holds
    // classes 1,3,5,7,9. Each bank is 3380x8 -> M10Ks rather than
    // ten 676x8 small banks. One read port per MAC lane.
    // A *registered* group base avoids a multiplier in the MAC address.
    wire [RW-1:0] next_group_base = group_base + FEATURES;
    wire [RW-1:0] safe_next_base = (group_idx==GROUPS-1) ?
                                     group_base : next_group_base;
    wire [RW-1:0] next_mac_addr = (feat_idx==FEATURES-1) ?
                                 safe_next_base : (group_base+lookahead_idx);
    wire [RW-1:0] ram_rd_row = ((state==ST_IDLE) && start) ? {RW{1'b0}} :
                               ((state==ST_MAC) ? next_mac_addr :
                                ((state==ST_SAVE) ? safe_next_base : ext_read_row));

    reg [3:0] external_bank_q;
    always @(posedge clk) external_bank_q <= ext_read_bank;
    wire signed [7:0] weight_read_q [0:LANES-1];
    wire signed [47:0] lane_next [0:LANES-1];
    genvar b;
    generate for (b=0;b<LANES;b=b+1) begin: BANK
        // V12 M10K hotfix: force an Intel simple dual-port embedded RAM.
        // Port A is synchronous WRITE, port B is synchronous READ.
        // 3380 x 8 bits per bank with LANES=2 (expected ~4 M10K each).
        // The original inferred reg-array unexpectedly mapped to 54k flip-flops.
        // Address B is registered on clock0; q_b is unregistered => one edge
        // of read latency, matching the previous weight_q <= mem[addr].
        wire [7:0] weight_q_bits;
        wire signed [7:0] weight_q = $signed(weight_q_bits);
        wire bank_write = ram_wr_valid && (ext_wr_bank == b);
        altsyncram #(
            .operation_mode("DUAL_PORT"),
            .width_a(8), .widthad_a(RW), .numwords_a(BANK_DEPTH),
            .width_b(8), .widthad_b(RW), .numwords_b(BANK_DEPTH),
            .address_reg_b("CLOCK0"),
            .outdata_reg_b("UNREGISTERED"),
            .outdata_aclr_b("NONE"),
            .ram_block_type("M10K"),
            .read_during_write_mode_mixed_ports("DONT_CARE"),
            .intended_device_family("Cyclone V"),
            .power_up_uninitialized("TRUE"),
            .lpm_type("altsyncram")
        ) weight_ram (
            .clock0(clk),
            .clocken0(1'b1),
            .wren_a(bank_write),
            .address_a(ext_wr_row),
            .data_a(ram_wr_data),
            .address_b(ram_rd_row),
            .rden_b(1'b1),
            .q_b(weight_q_bits)
        );
        wire signed [31:0] product =
            $signed(feature_data) * $signed(weight_q);
        assign weight_read_q[b]=weight_q;
        assign lane_next[b]=lane_accum[b] + {{16{product[31]}},product};
    end endgenerate

    reg signed [7:0] selected_weight_q;
    always @* begin
        selected_weight_q=8'sd0;
        for (integer c=0;c<LANES;c=c+1)
            if(external_bank_q==c) selected_weight_q=weight_read_q[c];
    end
    assign backward_weight_data=(backward_weight_index < NUM_WEIGHTS) ?
                                 selected_weight_q : 8'sd0;
    assign score_rd_data=(score_rd_index<CLASSES) ? scores[score_rd_index] : 48'sd0;
    assign train_bias_rd_data=(train_bias_rd_index<CLASSES) ?
                               bias_mem[train_bias_rd_index] : 32'sd0;
    wire argmax_candidate_wins=(argmax_candidate_score>argmax_best_score);

    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state<=ST_IDLE; feat_idx<=0;group_idx<=0;group_base<=0;
            busy<=0;done<=0;error<=0;predicted_digit<=0;mac_cycles<=0;
            argmax_best_score<=0;argmax_candidate_score<=0;
            argmax_best_digit<=0;argmax_scan_idx<=0;
            for(integer c=0;c<CLASSES;c=c+1) begin
                bias_mem[c]<=0; scores[c]<=0;
            end
            for(integer l=0;l<LANES;l=l+1)lane_accum[l]<=0;
            // BRAM contents intentionally not reset.
        end else begin
            if (train_weight_wr_en) begin
                if (busy || train_weight_wr_index>=NUM_WEIGHTS) error<=1'b1;
            end else if (weight_wr_en) begin
                if (busy || weight_wr_index>=NUM_WEIGHTS) error<=1'b1;
            end
            if (train_bias_wr_en) begin
                if (busy || train_bias_wr_index>=CLASSES) error<=1'b1;
                else bias_mem[train_bias_wr_index]<=train_bias_wr_data;
            end else if (bias_wr_en) begin
                if (busy || bias_wr_index>=CLASSES) error<=1'b1;
                else bias_mem[bias_wr_index]<=bias_wr_data;
            end
            if (start && state!=ST_IDLE) error<=1'b1;
            case(state)
                ST_IDLE: if(start) begin
                    busy<=1;done<=0;feat_idx<=0;group_idx<=0;group_base<=0;mac_cycles<=0;
                    for(integer l=0;l<LANES;l=l+1)lane_accum[l]<=0;
                    state<=ST_MAC;
                end
                ST_MAC: begin
                    mac_cycles<=mac_cycles+1'b1;
                    for(integer l=0;l<LANES;l=l+1)
                        lane_accum[l]<=lane_next[l];
                    if(feat_idx==FEATURES-1) begin
                        feat_idx<=0;
                        state<=ST_SAVE;
                    end else feat_idx<=feat_idx+1'b1;
                end
                ST_SAVE: begin
                    // Bias add in a separate cycle. Each score assigned once.
                    for(integer l=0;l<LANES;l=l+1) begin
                        scores[group_idx*LANES+l] <= lane_accum[l] +
                            {{16{bias_mem[group_idx*LANES+l][31]}},
                               bias_mem[group_idx*LANES+l]};
                        lane_accum[l]<=0;
                    end
                    if(group_idx==GROUPS-1)state<=ST_ARG_INIT;
                    else begin
                        group_idx<=group_idx+1'b1;
                        group_base<=next_group_base;
                        state<=ST_MAC;
                    end
                end
                ST_ARG_INIT: begin
                    argmax_best_score<=scores[0];argmax_best_digit<=0;
                    argmax_scan_idx<=4'd1;
                    if(CLASSES==1) begin
                        predicted_digit<=0;busy<=0;done<=1;state<=ST_IDLE;
                    end else state<=ST_ARG_FETCH;
                end
                ST_ARG_FETCH: begin
                    argmax_candidate_score<=scores[argmax_scan_idx];
                    state<=ST_ARG_COMPARE;
                end
                ST_ARG_COMPARE: begin
                    if(argmax_candidate_wins) begin
                        argmax_best_score<=argmax_candidate_score;
                        argmax_best_digit<=argmax_scan_idx;
                    end
                    if(argmax_scan_idx==CLASSES-1) begin
                        predicted_digit<=argmax_candidate_wins ?
                            argmax_scan_idx : argmax_best_digit;
                        busy<=0;done<=1;state<=ST_IDLE;
                    end else begin
                        argmax_scan_idx<=argmax_scan_idx+1'b1;
                        state<=ST_ARG_FETCH;
                    end
                end
                default:state<=ST_IDLE;
            endcase
        end
    end
    initial begin
        if (CLASSES<2 || CLASSES>10 || FEATURES<1 || FEATURES>1024 ||
            LANES<1 || LANES>CLASSES || (CLASSES%LANES)!=0 ||
            NUM_WEIGHTS!=FEATURES*CLASSES || NUM_WEIGHTS>8192)
            $error("V12 class-multiplexed FC: invalid parameters");
    end
endmodule
