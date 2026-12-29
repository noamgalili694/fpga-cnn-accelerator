`timescale 1ns/1ps
// Stage3: synthesizable, serial FC backward engine for multiclass hinge loss.
// Does NOT update weights. A later stage will add bounded on-chip SGD.
// For true label y and strongest other class r:
// if score[y] < score[r] + MARGIN, dScore[y]=-1, dScore[r]=+1.
// Else all score derivatives are zero. Ties: lowest competitor index.
// dW[c,i] = dScore[c] * feature[i]
// dFeature[i] = sum_c dScore[c] * W[c,i]
// The FC weight bank is shared read-only via a second port (no duplicate bank).
module cnn_v11_fc_backward_serial #(
    parameter integer FEATURES=676,
    parameter integer CLASSES=10,
    parameter integer NUM_WEIGHTS=FEATURES*CLASSES,
    parameter integer MARGIN=4,
    parameter integer SYNC_WEIGHT_INPUT=0, // 1: one-clock FC RAM read latency
    parameter integer REUSE_SHARED_FEATURES=0 // 1: use stable V6 feature bank (no 676x24 snapshot)
)(
    input wire clk,
    input wire rst_n,
    input wire start,
    input wire [3:0] label,
    output wire [3:0] score_index,
    input wire signed [47:0] score_data,
    output wire [9:0] feature_index,
    input wire signed [23:0] feature_data,
    output wire [9:0] shared_grad_feature_index,
    input wire signed [23:0] shared_grad_feature_data,
    output wire [12:0] weight_index,
    input wire signed [7:0] weight_data,
    input wire [12:0] grad_read_index,
    output wire signed [31:0] grad_read_data,
    input wire [9:0] feature_grad_read_index,
    output wire signed [31:0] feature_grad_read_data,
    input wire [3:0] delta_read_index,
    output reg signed [1:0] delta_read_data,
    output reg [3:0] rival_class,
    output reg update_needed,
    output reg busy, done, error,
    output reg [31:0] backward_cycles
);
    localparam [2:0] ST_IDLE=3'd0, ST_SCAN=3'd1, ST_PREP=3'd2,
                     ST_GRAD=3'd3, ST_FINISH=3'd4, ST_WEIGHT_WAIT=3'd5;
    reg [2:0] state;
    reg [3:0] label_q, scan_idx, cls_idx, best_idx;
    reg [9:0] feat_idx;
    reg [12:0] linear_idx;
    reg signed [47:0] label_score, best_score;
    reg best_valid;
    // Gradients are reconstructed from the stable pooled feature bank.
    // REUSE_SHARED_FEATURES=1 removes the 676x24-bit snapshot entirely.
    // The parent must arbitrate its V6 feature read index between forward,
    // backward and gradient readback/weight update (mutually exclusive).
    // REUSE_SHARED_FEATURES=0 retains the legacy standalone unit behavior.
    // Sum of at most two signed INT8 weights: exact range [-255, 255].
    // Signed nine bits suffice; sign-extend for the original 32-bit interface.
    reg signed [8:0] feature_grad_mem [0:FEATURES-1];
    assign score_index=scan_idx;
    assign feature_index=feat_idx;
    assign weight_index=linear_idx;

    // Constant-range decode: index = class*FEATURES + feature.
    // Avoid general hardware division/modulo and give Quartus bounded ranges.
    reg [9:0] grad_feature_idx;
    reg [3:0] grad_class_idx;
    reg grad_index_valid;
    always @* begin
        grad_feature_idx = 10'd0;
        grad_class_idx = 4'd0;
        grad_index_valid = 1'b0;
        for (integer c=0; c<CLASSES; c=c+1) begin
            if ((grad_read_index >= c*FEATURES) &&
                (grad_read_index < (c+1)*FEATURES) &&
                (grad_read_index < NUM_WEIGHTS)) begin
                grad_feature_idx = 10'(grad_read_index - c*FEATURES);
                grad_class_idx = 4'(c);
                grad_index_valid = 1'b1;
            end
        end
    end
    assign shared_grad_feature_index = grad_feature_idx;
    wire signed [23:0] stored_feature;
    generate if (REUSE_SHARED_FEATURES) begin : USE_FORWARD_FEATURE_BANK
        assign stored_feature = shared_grad_feature_data;
    end else begin : LEGACY_FEATURE_SNAPSHOT
        reg signed [23:0] feature_snapshot [0:FEATURES-1];
        always @(posedge clk) begin
            if (state==ST_GRAD && cls_idx==0)
                feature_snapshot[feat_idx] <= feature_data;
        end
        assign stored_feature = feature_snapshot[grad_feature_idx];
    end endgenerate
    wire signed [31:0] stored_feature_32 = {{8{stored_feature[23]}},stored_feature};
    assign grad_read_data = (!grad_index_valid || !update_needed) ? 32'sd0 :
        (grad_class_idx==label_q) ? -stored_feature_32 :
        (grad_class_idx==rival_class) ? stored_feature_32 : 32'sd0;
    wire signed [8:0] stored_feature_grad = feature_grad_mem[feature_grad_read_index];
    assign feature_grad_read_data = (feature_grad_read_index<FEATURES)
        ? {{23{stored_feature_grad[8]}},stored_feature_grad} : 32'sd0;

    always @* begin
        delta_read_data=2'sd0;
        if(done && update_needed) begin
            if(delta_read_index==label_q) delta_read_data=-2'sd1;
            else if(delta_read_index==rival_class) delta_read_data=2'sd1;
        end
    end

    wire signed [48:0] label_score_ext={label_score[47],label_score};
    wire signed [48:0] best_score_ext={best_score[47],best_score};
    wire margin_violated=label_score_ext<(best_score_ext+MARGIN);
    wire signed [8:0] weight_extended={{1{weight_data[7]}},weight_data};
    reg signed [8:0] next_feat_contribution;
    always @* begin
        next_feat_contribution=9'sd0;
        if(update_needed) begin
            if(cls_idx==label_q)
                next_feat_contribution=-weight_extended;
            else if(cls_idx==rival_class)
                next_feat_contribution=weight_extended;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state<=ST_IDLE;
            busy<=1'b0;done<=1'b0;error<=1'b0;
            update_needed<=1'b0; rival_class<=0;
            scan_idx<=0; label_q<=0; cls_idx<=0;
            feat_idx<=0; linear_idx<=0;
            label_score<=0;best_score<=0;best_valid<=0;
            backward_cycles<=0;
            // feature_snapshot and feature_grad_mem are overwritten during
            // every valid backward pass; no memory reset for RAM inference.
        end else begin
            if(start && state!=ST_IDLE) error<=1'b1;
            case(state)
                ST_IDLE: if(start) begin
                    error<=1'b0;
                    done<=1'b0;
                    if(label>=CLASSES) begin
                        error<=1'b1;
                        done<=1'b1;
                        update_needed<=1'b0;
                    end else begin
                        label_q<=label;
                        busy<=1'b1;
                        backward_cycles<=0;
                        scan_idx<=0;
                        best_score<=48'sh800000000000;
                        best_valid<=1'b0;
                        update_needed<=1'b0;
                        rival_class<=0;
                        state<=ST_SCAN;
                    end
                end
                ST_SCAN: begin
                    backward_cycles<=backward_cycles+1'b1;
                    if(scan_idx==label_q) label_score<=score_data;
                    else if(!best_valid || score_data>best_score) begin
                        best_score<=score_data;
                        best_idx<=scan_idx;
                        best_valid<=1'b1;
                    end
                    if(scan_idx==CLASSES-1) state<=ST_PREP;
                    else scan_idx<=scan_idx+1'b1;
                end
                ST_PREP: begin
                    backward_cycles<=backward_cycles+1'b1;
                    update_needed<=margin_violated;
                    rival_class<=best_idx;
                    feat_idx<=0;cls_idx<=0;linear_idx<=0;
                    state<=SYNC_WEIGHT_INPUT ? ST_WEIGHT_WAIT : ST_GRAD;
                end
                ST_WEIGHT_WAIT: begin
                    // RAM reads weight_index on this clock; ST_GRAD uses q next clock.
                    backward_cycles<=backward_cycles+1'b1;
                    state<=ST_GRAD;
                end
                ST_GRAD: begin
                    backward_cycles<=backward_cycles+1'b1;
                    if(cls_idx==0) begin
                        feature_grad_mem[feat_idx]<=next_feat_contribution;
                    end
                    else
                        feature_grad_mem[feat_idx]<=feature_grad_mem[feat_idx]+next_feat_contribution;
                    if(feat_idx==FEATURES-1) begin
                        if(cls_idx==CLASSES-1) state<=ST_FINISH;
                        else begin
                            feat_idx<=0;
                            cls_idx<=cls_idx+1'b1;
                            linear_idx<=linear_idx+1'b1;
                            state<=SYNC_WEIGHT_INPUT ? ST_WEIGHT_WAIT : ST_GRAD;
                        end
                    end else begin
                        feat_idx<=feat_idx+1'b1;
                        linear_idx<=linear_idx+1'b1;
                        state<=SYNC_WEIGHT_INPUT ? ST_WEIGHT_WAIT : ST_GRAD;
                    end
                end
                ST_FINISH: begin
                    backward_cycles<=backward_cycles+1'b1;
                    busy<=1'b0;
                    done<=1'b1;
                    state<=ST_IDLE;
                end
                default:state<=ST_IDLE;
            endcase
        end
    end
endmodule
