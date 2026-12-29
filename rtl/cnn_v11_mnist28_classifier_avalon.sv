`timescale 1ns/1ps
// V11 Stage2: wraps the Stage1 28x28 Conv->Leaky->Pool image core
// and attaches a fully on-chip time-multiplexed 676x10 FC classifier.
// The original Stage1 CSR map (word addresses 0x000..0x103) is preserved.
// New FC word addresses: 0x110..0x119. FPGA stores all 6760 weights.
// Host must load all FC weights before the first RUN.
// No host computation occurs between core RUN and FC classification.
module cnn_v11_mnist28_classifier_avalon(
    input wire clk, input wire rst_n,
    input wire [8:0] avs_address,
    input wire avs_write, avs_read,
    input wire [31:0] avs_writedata,
    output reg [31:0] avs_readdata
);
    localparam [8:0] FC_WEIGHT_IDX=9'h110,
                     FC_WEIGHT_DATA=9'h111,
                     FC_BIAS_IDX=9'h112,
                     FC_BIAS_DATA=9'h113,
                     FC_SCORE_IDX=9'h114,
                     FC_SCORE_LOW=9'h115,
                     FC_SCORE_HIGH=9'h116,
                     FC_PRED=9'h117,
                     FC_STATUS=9'h118,
                     FC_ID=9'h119;
    wire child_select=(avs_address<9'h110);
    // Stage6 autonomous TRAIN: preserve Stage1..5 CSR commands and add
    // a single host command at 0x140. All mathematics remains in existing RTL.
    localparam [4:0] A_IDLE=0,A_ISSUE_RUN=1,A_WAIT_CLEAR=2,
        A_WAIT_CONV=3,A_WAIT_FC_BUSY=4,A_WAIT_FC_DONE=5,
        A_PULSE_BP=6,A_WAIT_BP_BUSY=7,A_WAIT_BP_DONE=8,
        A_PULSE_CB=9,A_WAIT_CB_BUSY=10,A_WAIT_CB_DONE=11,
        A_PULSE_UPDATE=12,A_WAIT_UPDATE_BUSY=13,A_WAIT_UPDATE_DONE=14,
        A_FINISH=15,A_FAIL=16;
    reg [4:0] auto_state;
    wire auto_busy=(auto_state!=A_IDLE);
    reg auto_done,auto_error,auto_last_update;
    reg [31:0] auto_cycles,auto_sample_count,auto_update_count;
    reg [3:0] auto_last_prediction,auto_last_label;
    wire auto_run_req=(auto_state==A_ISSUE_RUN);
    wire [8:0] forwarded_address=auto_run_req?9'h001:avs_address;
    wire [31:0] forwarded_writedata=auto_run_req?32'd1:avs_writedata;

    wire [31:0] child_rdata;
    wire child_done;
    wire frame_ready_to_run,frame_error;
    wire [6271:0] cb_image_data;
    wire [1351:0] cb_argmax_data;
    wire [2703:0] cb_relu_mask_data;
    reg cb_start_pulse;
    reg train_start_pulse;
    wire train_busy,train_done,train_error;
    wire [31:0] train_cycles;
    wire [12:0] train_fc_idx;
    wire signed [7:0] train_fc_old,train_fc_new;
    wire signed [31:0] train_fc_grad;
    wire train_fc_write;
    wire [3:0] train_bias_idx;
    wire signed [31:0] train_bias_old,train_bias_new;
    wire signed [1:0] train_delta;
    wire train_bias_write;
    wire [5:0] train_conv_grad_idx;
    wire signed [63:0] train_conv_grad;
    wire [3:0] train_conv_tap;
    wire signed [31:0] train_conv_old_packed;
    wire signed [7:0] train_conv_new;
    wire [3:0] train_conv_begin,train_conv_wr,train_conv_commit;
    wire [3:0] train_conv_begin_ready,train_conv_wr_ready,train_conv_commit_ready;
    reg [5:0] conv_weight_read_idx;
    // Stage14: 1 = joint Conv+FC (reset default); 0 = FC-only, Conv weights frozen.
    reg conv_update_enable;
    wire cb_busy,cb_done,cb_error;
    wire [31:0] cb_cycles;
    reg [5:0] cb_grad_read_index;
    wire signed [63:0] cb_grad_read_data;
    wire [9:0] cb_feature_grad_index;
    wire [9:0] shared_feature_grad_index;
    wire signed [31:0] shared_feature_grad_data;
    wire signed [23:0] feature_data;
    wire [9:0] feature_idx;
    wire fc_busy,fc_done,fc_error;
    wire [3:0] prediction;
    wire [3:0] bp_score_index,bp_rival;
    wire [9:0] bp_feature_index;
    wire [9:0] bp_grad_feature_index;
    wire [12:0] bp_weight_index;
    wire signed [7:0] bp_weight_data;
    wire signed [31:0] bp_fc_grad_data,bp_feature_grad_data;
    wire signed [1:0] bp_delta_data;
    wire bp_busy,bp_done,bp_error,bp_update;
    wire [31:0] bp_cycles;
    reg [3:0] training_label,bp_delta_idx;
    reg [12:0] bp_fc_grad_idx;
    reg [9:0] bp_feature_grad_idx;
    reg bp_start_pulse;
    wire signed [47:0] score_data;
    wire [31:0] mac_cycles;
    reg [12:0] weight_idx;
    reg [3:0] bias_idx,score_idx;
    // Stage5: the multiplexed read indices must appear after all the
    // index/busy registers have been declared. Otherwise older ModelSim
    // may create implicit nets and then flag duplicate declarations.
    // Stage17 CSR readback fix: FC RAM has a registered read output.
    // Outside active BP/update, keep the host-selected weight address on
    // the RAM read port. The host sets weight_idx via CSR 0x110 and reads
    // the prefetched value through CSR 0x137 on a later bus transaction.
    // Selecting weight_idx only when avs_read is asserted is too late for
    // the zero-wait read-data mux: weight_read_q still holds the old word.
    wire [12:0] fc_backward_read_idx = train_busy ? train_fc_idx :
        (bp_busy ? bp_weight_index : weight_idx);
    wire [12:0] fc_gradient_read_idx=train_busy ? train_fc_idx : bp_fc_grad_idx;
    wire [3:0] delta_read_idx=train_busy ? train_bias_idx : bp_delta_idx;
    wire [3:0] conv_read_tap=train_busy ? train_conv_tap : 4'(conv_weight_read_idx%9);
    wire [5:0] conv_gradient_read_idx=train_busy ? train_conv_grad_idx : cb_grad_read_index;
    reg prev_child_done;
    reg interface_error;
    // Sticky DONE from Stage1: only its rising edge launches the classifier.
    wire start_fc=child_done && !prev_child_done;
    assign shared_feature_grad_index = (cb_busy || cb_start_pulse) ?
                                       cb_feature_grad_index : bp_feature_grad_idx;
    wire blocked_command=(auto_busy||fc_busy||bp_busy||bp_start_pulse||cb_busy||cb_start_pulse||train_busy||train_start_pulse) &&
                         avs_write && avs_address==9'h001;
    wire blocked_weights=(auto_busy||fc_busy||bp_busy||bp_start_pulse||cb_busy||cb_start_pulse||train_busy||train_start_pulse) && avs_write &&
                         (avs_address==FC_WEIGHT_DATA || avs_address==FC_BIAS_DATA);
    // OPT5: one V6 feature read mux serves FC MAC, BP accumulation, and
    // post-BP dW reconstruction.  The controller keeps V6 features stable
    // until the entire weight-update sequence has finished.
    // CSR 0x124 requires the requested dW feature when not busy.
    wire grad_feature_request = train_busy || (avs_read && avs_address==9'h124);
    // Both the FC MAC and the shared-gradient reader use ONE synchronous
    // pooled-feature read port. fc_serial outputs a one-ahead address during
    // MAC, and 0 on the start edge; weight and feature q align at MAC edge.
    // Host writes to CSR 0x123 must prefetch dW's feature on the write edge,
    // since host readback uses the legacy zero-wait CSR 0x124 interface.
    reg [9:0] csr_grad_prefetch_idx;
    always @* begin
        csr_grad_prefetch_idx=10'd0;
        for(integer cls=0;cls<10;cls=cls+1)
            if ((avs_writedata >= cls*676) && (avs_writedata < (cls+1)*676))
                csr_grad_prefetch_idx=10'(avs_writedata-cls*676);
    end
    wire csr_grad_index_write = avs_write && avs_address==9'h123 && !auto_busy && !bp_busy && !fc_busy && !train_busy;
    wire [9:0] selected_feature_index = bp_busy ? bp_feature_index :
        ((fc_busy || start_fc) ? feature_idx :
         (train_busy ? bp_grad_feature_index :
          (csr_grad_index_write ? csr_grad_prefetch_idx :
           (grad_feature_request ? bp_grad_feature_index : feature_idx))));
    wire [3:0] selected_score_index=bp_busy?bp_score_index:score_idx;
    // Block staging writes while a gradient frame consumes the previous image.
    wire blocked_image=(auto_busy||bp_busy||bp_start_pulse||cb_busy||cb_start_pulse||train_busy||train_start_pulse) && avs_write &&
                       (avs_address>=9'h040 && avs_address<=9'h103);
    // Block all host modifications to the input and Conv kernels while
    // FC/Conv gradients or Stage5 learned-weight commits are in flight.
    wire child_write=auto_run_req || (avs_write && child_select && !auto_busy &&
        !blocked_command && !blocked_image && !train_busy && !train_start_pulse);
    cnn_v11_mnist28_avalon_forward #(.FEATURE_BRAM(1)) conv_pool (
        .clk(clk),.rst_n(rst_n),
        .train_active(train_busy),
        .train_begin_valid(train_conv_begin),
        .train_wr_valid(train_conv_wr),
        .train_commit_valid(train_conv_commit),
        .train_tap(conv_read_tap),
        .train_wr_data(train_conv_new),
        .train_begin_ready(train_conv_begin_ready),
        .train_wr_ready(train_conv_wr_ready),
        .train_commit_ready(train_conv_commit_ready),
        .train_kernel_weights(train_conv_old_packed),
        .avs_address(forwarded_address),
        .avs_write(child_write),.avs_read(avs_read&&child_select&&!auto_run_req),
        .avs_writedata(forwarded_writedata),.avs_readdata(child_rdata),
        .fc_feature_idx(selected_feature_index),.fc_feature_data(feature_data),
        .fc_frame_done(child_done),
        .fc_frame_ready(frame_ready_to_run),.fc_frame_error(frame_error),
        .cb_image_data(cb_image_data),.cb_argmax_data(cb_argmax_data),
        .cb_relu_mask_data(cb_relu_mask_data)
    );
    wire fc_weight_write=avs_write && avs_address==FC_WEIGHT_DATA && !blocked_weights && !fc_busy;
    wire fc_bias_write=avs_write && avs_address==FC_BIAS_DATA && !blocked_weights && !fc_busy;
    cnn_v12_fc_parallel #(.SYNC_FEATURE_INPUT(1)) classifier (
        .clk(clk),.rst_n(rst_n),.start(start_fc),
        .feature_index(feature_idx),.feature_data(feature_data),
        .weight_wr_en(fc_weight_write),.weight_wr_index(weight_idx),
        .weight_wr_data(avs_writedata[7:0]),
        .backward_weight_index(fc_backward_read_idx),
        .backward_weight_data(bp_weight_data),
        .train_weight_wr_en(train_fc_write),.train_weight_wr_index(train_fc_idx),
        .train_weight_wr_data(train_fc_new),
        .train_bias_wr_en(train_bias_write),.train_bias_wr_index(train_bias_idx),
        .train_bias_wr_data(train_bias_new),
        .train_bias_rd_index(train_busy?train_bias_idx:bias_idx),
        .train_bias_rd_data(train_bias_old),
        .bias_wr_en(fc_bias_write),.bias_wr_index(bias_idx),
        .bias_wr_data(avs_writedata),
        .score_rd_index(selected_score_index),.score_rd_data(score_data),
        .predicted_digit(prediction),.busy(fc_busy),.done(fc_done),.error(fc_error),
        .mac_cycles(mac_cycles)
    );
    assign train_fc_old=bp_weight_data;
    // Stage3 multiclass hinge backward. Stage5 consumes its finished gradients.
    cnn_v11_fc_backward_serial #(
        .MARGIN(4),.SYNC_WEIGHT_INPUT(1),.REUSE_SHARED_FEATURES(1)
    ) fc_backward (
        .clk(clk),.rst_n(rst_n),.start(bp_start_pulse),.label(training_label),
        .score_index(bp_score_index),.score_data(score_data),
        .feature_index(bp_feature_index),.feature_data(feature_data),
        .shared_grad_feature_index(bp_grad_feature_index),
        .shared_grad_feature_data(feature_data),
        .weight_index(bp_weight_index),.weight_data(bp_weight_data),
        .grad_read_index(fc_gradient_read_idx),.grad_read_data(bp_fc_grad_data),
        .feature_grad_read_index(shared_feature_grad_index),
        .feature_grad_read_data(shared_feature_grad_data),
        .delta_read_index(delta_read_idx),.delta_read_data(bp_delta_data),
        .rival_class(bp_rival),.update_needed(bp_update),
        .busy(bp_busy),.done(bp_done),.error(bp_error),
        .backward_cycles(bp_cycles)
    );
    assign bp_feature_grad_data=shared_feature_grad_data;
    assign train_fc_grad=bp_fc_grad_data;
    assign train_delta=bp_delta_data;
    cnn_v11_conv_backward_serial conv_backward (
        .clk(clk),.rst_n(rst_n),.start(cb_start_pulse),
        .image_data(cb_image_data),.argmax_data(cb_argmax_data),
        .relu_mask_data(cb_relu_mask_data),
        .feature_grad_read_index(cb_feature_grad_index),
        .feature_grad_read_data(shared_feature_grad_data),
        .gradient_read_index(conv_gradient_read_idx),
        .gradient_read_data(cb_grad_read_data),
        .busy(cb_busy),.done(cb_done),.error(cb_error),.cycles(cb_cycles)
    );
    assign train_conv_grad=cb_grad_read_data;
    cnn_v11_weight_update_serial #(.SYNC_FC_READ(1)) weight_update (
        .clk(clk),.rst_n(rst_n),.start(train_start_pulse),
        .update_needed(bp_update),.conv_update_enable(conv_update_enable),
        .fc_index(train_fc_idx),.fc_old(train_fc_old),.fc_grad(train_fc_grad),
        .fc_write(train_fc_write),.fc_new(train_fc_new),
        .bias_index(train_bias_idx),.bias_old(train_bias_old),
        .bias_delta(train_delta),.bias_write(train_bias_write),.bias_new(train_bias_new),
        .conv_grad_index(train_conv_grad_idx),.conv_grad(train_conv_grad),
        .conv_weight_index(train_conv_tap),.conv_old_packed(train_conv_old_packed),
        .conv_new(train_conv_new),
        .conv_begin(train_conv_begin),.conv_begin_ready(train_conv_begin_ready),
        .conv_write(train_conv_wr),.conv_write_ready(train_conv_wr_ready),
        .conv_commit(train_conv_commit),.conv_commit_ready(train_conv_commit_ready),
        .busy(train_busy),.done(train_done),.error(train_error),.cycles(train_cycles)
    );
    always @* begin
        avs_readdata=32'd0;
        if(avs_read) begin
            if(child_select) avs_readdata=child_rdata;
            else case(avs_address)
                FC_WEIGHT_IDX: avs_readdata={19'd0,weight_idx};
                FC_BIAS_IDX: avs_readdata={28'd0,bias_idx};
                FC_SCORE_IDX: avs_readdata={28'd0,score_idx};
                FC_SCORE_LOW: avs_readdata=score_data[31:0];
                FC_SCORE_HIGH: avs_readdata={{16{score_data[47]}},score_data[47:32]};
                FC_PRED: avs_readdata={28'd0,prediction};
                // bit0 BUSY bit1 DONE bit2 ERROR
                FC_STATUS: avs_readdata={29'd0,(fc_error|interface_error),fc_done,fc_busy};
                FC_ID: avs_readdata=32'h4D4E3132; // MN12
                9'h11A: avs_readdata=mac_cycles;
                // Stage3 register map (word addresses 0x120..0x12A)
                9'h120: avs_readdata={28'd0,training_label};
                9'h122: avs_readdata={28'd0,bp_update,(bp_error|interface_error),bp_done,bp_busy};
                9'h123: avs_readdata={19'd0,bp_fc_grad_idx};
                9'h124: avs_readdata=bp_fc_grad_data;
                9'h125: avs_readdata={22'd0,bp_feature_grad_idx};
                9'h126: avs_readdata=bp_feature_grad_data;
                9'h127: avs_readdata={28'd0,bp_delta_idx};
                9'h128: avs_readdata={{30{bp_delta_data[1]}},bp_delta_data};
                9'h129: avs_readdata={28'd0,bp_rival};
                9'h12A: avs_readdata=bp_cycles;
                9'h12B: avs_readdata=32'h4D4E3133; // "MN13"
                // Stage4 Conv backward read-only results and command.
                // 12C START, 12D STATUS, 12E READ_INDEX, 12F/130 dW 64-bit,
                // 131 cycles, 132 ID (MN14).
                9'h12D: avs_readdata={29'd0,(cb_error|interface_error),cb_done,cb_busy};
                9'h12E: avs_readdata={26'd0,cb_grad_read_index};
                9'h12F: avs_readdata=cb_grad_read_data[31:0];
                9'h130: avs_readdata=cb_grad_read_data[63:32];
                9'h131: avs_readdata=cb_cycles;
                9'h132: avs_readdata=32'h4D4E3134; // "MN14"
                // Stage5 on-chip learner. 133 command;134 status;135 cycles;136 ID.
                // Read back fully trained FC+Conv weights (not only testbench RAM).
                9'h134: avs_readdata={29'd0,(train_error|interface_error),train_done,train_busy};
                9'h135: avs_readdata=train_cycles;
                9'h136: avs_readdata=32'h4D4E3135; // "MN15"
                9'h137: avs_readdata={{24{bp_weight_data[7]}},bp_weight_data};
                9'h138: avs_readdata=train_bias_old;
                9'h139: avs_readdata={{24{train_conv_old_packed[(conv_weight_read_idx/9)*8+7]}},
                                      train_conv_old_packed[(conv_weight_read_idx/9)*8 +:8]};
                9'h13A: avs_readdata={26'd0,conv_weight_read_idx};
                // Stage6 autonomous train status: BUSY, DONE, ERROR, LAST_UPDATED.
                9'h141: avs_readdata={28'd0,auto_last_update,auto_error,auto_done,auto_busy};
                9'h142: avs_readdata=auto_cycles;
                9'h143: avs_readdata=32'h4D4E3136; // MN16
                9'h144: avs_readdata=auto_sample_count;
                9'h145: avs_readdata=auto_update_count;
                9'h146: avs_readdata={24'd0,auto_last_label,auto_last_prediction};
                9'h147: avs_readdata={27'd0,auto_state};
                9'h148: avs_readdata={31'd0,conv_update_enable}; // Stage14, word addr
                default: avs_readdata=32'd0;
            endcase
        end
    end
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            weight_idx<=0;bias_idx<=0;score_idx<=0;
            prev_child_done<=0;interface_error<=0;
            training_label<=0;bp_delta_idx<=0;
            bp_fc_grad_idx<=0;bp_feature_grad_idx<=0;
            bp_start_pulse<=0;
            cb_start_pulse<=0;cb_grad_read_index<=0;
            train_start_pulse<=0;conv_weight_read_idx<=0;
            auto_state<=A_IDLE;auto_done<=0;auto_error<=0;
            auto_last_update<=0;auto_cycles<=0;
            auto_sample_count<=0;auto_update_count<=0;
            auto_last_prediction<=0;auto_last_label<=0;
            conv_update_enable<=1'b1; // preserve Stage6 joint behavior on reset
        end else begin
            prev_child_done<=child_done;
            bp_start_pulse<=1'b0;
            cb_start_pulse<=1'b0;
            train_start_pulse<=1'b0;
            if(auto_busy) auto_cycles<=auto_cycles+1'b1;
            // Timeout protects a host against a permanent BUSY if any module
            // fails to finish. No subsequent TRAIN is allowed while BUSY.
            if(auto_busy && auto_state!=A_FAIL && auto_cycles>32'd300000)auto_state<=A_FAIL;
            else case(auto_state)
                A_IDLE: ;
                A_ISSUE_RUN: auto_state<=A_WAIT_CLEAR;
                A_WAIT_CLEAR: if(!child_done)auto_state<=A_WAIT_CONV;
                A_WAIT_CONV: if(frame_error)auto_state<=A_FAIL;
                    else if(child_done)auto_state<=A_WAIT_FC_BUSY;
                A_WAIT_FC_BUSY: if(fc_error)auto_state<=A_FAIL;
                    else if(fc_busy)auto_state<=A_WAIT_FC_DONE;
                A_WAIT_FC_DONE: if(fc_error)auto_state<=A_FAIL;
                    else if(fc_done && !fc_busy)begin
                        auto_last_prediction<=prediction;
                        auto_state<=A_PULSE_BP;
                    end
                A_PULSE_BP: begin bp_start_pulse<=1'b1;auto_state<=A_WAIT_BP_BUSY;end
                A_WAIT_BP_BUSY: if(bp_error)auto_state<=A_FAIL;
                    else if(bp_busy)auto_state<=A_WAIT_BP_DONE;
                A_WAIT_BP_DONE: if(bp_error)auto_state<=A_FAIL;
                    else if(bp_done && !bp_busy)begin
                        auto_last_update<=bp_update;
                        // With frozen Conv, skip 76k-cycle Conv backward entirely.
                        auto_state<=bp_update ? (conv_update_enable ? A_PULSE_CB : A_PULSE_UPDATE) : A_FINISH;
                    end
                A_PULSE_CB: begin cb_start_pulse<=1'b1;auto_state<=A_WAIT_CB_BUSY;end
                A_WAIT_CB_BUSY: if(cb_error)auto_state<=A_FAIL;
                    else if(cb_busy)auto_state<=A_WAIT_CB_DONE;
                A_WAIT_CB_DONE: if(cb_error)auto_state<=A_FAIL;
                    else if(cb_done && !cb_busy)auto_state<=A_PULSE_UPDATE;
                A_PULSE_UPDATE: begin train_start_pulse<=1'b1;auto_state<=A_WAIT_UPDATE_BUSY;end
                A_WAIT_UPDATE_BUSY: if(train_error)auto_state<=A_FAIL;
                    else if(train_busy)auto_state<=A_WAIT_UPDATE_DONE;
                A_WAIT_UPDATE_DONE: if(train_error)auto_state<=A_FAIL;
                    else if(train_done && !train_busy)auto_state<=A_FINISH;
                A_FINISH: begin
                    auto_done<=1'b1;
                    auto_sample_count<=auto_sample_count+1'b1;
                    if(auto_last_update)auto_update_count<=auto_update_count+1'b1;
                    auto_state<=A_IDLE;
                end
                A_FAIL: begin auto_error<=1'b1;auto_done<=1'b1;auto_state<=A_IDLE;end
                default: begin auto_error<=1'b1;auto_state<=A_IDLE;end
            endcase
            if(blocked_command||blocked_weights||blocked_image) interface_error<=1'b1;
            if(avs_write) begin
                case(avs_address)
                    FC_WEIGHT_IDX: if(!auto_busy && !fc_busy && !train_busy && avs_writedata<6760)
                        weight_idx<=avs_writedata[12:0];
                        else interface_error<=1;
                    FC_BIAS_IDX: if(!auto_busy && !fc_busy && !train_busy && avs_writedata<10)
                        bias_idx<=avs_writedata[3:0];
                        else interface_error<=1;
                    FC_SCORE_IDX: if(avs_writedata<10)
                        score_idx<=avs_writedata[3:0];
                        else interface_error<=1;
                    9'h120: if(!auto_busy && !bp_busy && !bp_start_pulse && avs_writedata<10)
                        training_label<=avs_writedata[3:0];
                        else interface_error<=1'b1;
                    9'h121: if(!auto_busy && avs_writedata==1 && fc_done && !fc_busy &&
                                  child_done && !bp_busy && !bp_start_pulse && !train_busy && !train_start_pulse && !cb_busy)
                        bp_start_pulse<=1'b1;
                        else interface_error<=1'b1;
                    9'h123: if(avs_writedata<6760) bp_fc_grad_idx<=avs_writedata[12:0];
                        else interface_error<=1'b1;
                    9'h125: if(avs_writedata<676) bp_feature_grad_idx<=avs_writedata[9:0];
                        else interface_error<=1'b1;
                    9'h127: if(avs_writedata<10) bp_delta_idx<=avs_writedata[3:0];
                        else interface_error<=1'b1;
                    9'h12C: if(!auto_busy && avs_writedata==1 && bp_done && !bp_busy &&
                                   !bp_error && !fc_busy && child_done &&
                                   !cb_busy && !cb_start_pulse && !train_busy && !train_start_pulse)
                        cb_start_pulse<=1'b1;
                        else interface_error<=1'b1;
                    9'h12E: if(avs_writedata<36) cb_grad_read_index<=avs_writedata[5:0];
                        else interface_error<=1'b1;
                    9'h133: if(!auto_busy && avs_writedata==1 && cb_done && !cb_busy &&
                               !cb_error && bp_done && !bp_busy && !fc_busy &&
                               !train_busy && !train_start_pulse && child_done)
                        train_start_pulse<=1'b1;
                        else interface_error<=1'b1;
                    9'h13A: if(!auto_busy && !train_busy && avs_writedata<36)
                        conv_weight_read_idx<=avs_writedata[5:0];
                        else interface_error<=1'b1;
                    // Do not change optimizer mode during a frame or update.
                    9'h148: if(!auto_busy && !train_busy && !bp_busy && !cb_busy &&
                                  !fc_busy && avs_writedata<=32'd1)
                        conv_update_enable<=avs_writedata[0];
                        else interface_error<=1'b1;
                    // Auto training starts only with a fully staged image.
                    9'h140: if(avs_writedata==32'd1 && !auto_busy &&
                                  frame_ready_to_run && !fc_busy && !bp_busy &&
                                  !cb_busy && !train_busy && !bp_start_pulse &&
                                  !cb_start_pulse && !train_start_pulse &&
                                  training_label<10)begin
                        auto_state<=A_ISSUE_RUN;
                        auto_done<=1'b0;auto_error<=1'b0;
                        auto_last_update<=1'b0;
                        auto_cycles<=0;
                        auto_last_label<=training_label;
                    end else interface_error<=1'b1;
                    default: ;
                endcase
            end
        end
    end
endmodule
