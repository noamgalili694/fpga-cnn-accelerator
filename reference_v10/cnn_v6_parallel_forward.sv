`timescale 1ns/1ps
// CNN V6 Stage 1: parameterized PARALLEL multi-kernel forward engine.
// One shared window_generator fans out each 3x3 window atomically to
// NUM_KERNELS identical V4/V3 conv_engine instances (one serial MAC each).
// Each lane has its own atomic trainable weight bank and ReLU/MaxPool/Mask.
//
// This is a FORWARD-only evaluation core. No V4 training integration yet.
// Begin -> nine WRITEs -> Commit can be issued to each lane independently
// only BETWEEN frames. Inputs use ready/valid. All results are held while
// feature_map_valid && !feature_map_ready. The source must hold payloads.
//
// Packed conventions, lane k: 
//   feature_map_data[(k*POOL_N+j)*24 +: 24] is signed pool output j.
//   feature_argmax[(k*POOL_N+j)*2 +: 2] is 0=TL,1=TR,2=BL,3=BR.
//   feature_relu_mask[k*MAP_N+i] is the derivative mask for conv cell i.
//   wr_addr[k*4 +: 4], wr_data[k*8 +: 8] are per-kernel update buses.
module cnn_v6_parallel_forward #(
    parameter integer IMAGE_W = 6,
    parameter integer IMAGE_H = 6,
    parameter integer NUM_KERNELS = 4,
    parameter integer FEATURE_BRAM = 0 // Stage17 V11 only, default legacy packed interface
)(
    input  wire                                  clk,
    input  wire                                  rst_n,
    // Read-ahead synchronous feature port (only used in FEATURE_BRAM mode).
    input  wire [((NUM_KERNELS*((IMAGE_W-2)*(IMAGE_H-2)/4)<=2)?1:$clog2(NUM_KERNELS*((IMAGE_W-2)*(IMAGE_H-2)/4)))-1:0] feature_rd_index,
    output wire signed [23:0]                    feature_rd_data,
    input  wire [3:0]                            train_rd_addr,
    output wire [NUM_KERNELS*8-1:0]             train_rd_data,
    input  wire                                  frame_start_valid,
    output wire                                  frame_start_ready,
    input  wire                                  pixel_valid,
    output wire                                  pixel_ready,
    input  wire signed [7:0]                     pixel_data,

    input  wire [NUM_KERNELS-1:0]                update_begin_valid,
    output wire [NUM_KERNELS-1:0]                update_begin_ready,
    input  wire [NUM_KERNELS-1:0]                wr_valid,
    output wire [NUM_KERNELS-1:0]                wr_ready,
    input  wire [NUM_KERNELS*4-1:0]              wr_addr,
    input  wire [NUM_KERNELS*8-1:0]              wr_data,
    output wire [NUM_KERNELS-1:0]                wr_addr_valid,
    output wire [NUM_KERNELS-1:0]                wr_error,
    input  wire [NUM_KERNELS-1:0]                update_commit_valid,
    output wire [NUM_KERNELS-1:0]                update_commit_ready,
    output wire [NUM_KERNELS-1:0]                update_active,
    output wire [NUM_KERNELS-1:0]                kernel_usable,

    output wire                                  feature_map_valid,
    input  wire                                  feature_map_ready,
    output wire [NUM_KERNELS*24*((IMAGE_W-2)*(IMAGE_H-2)/4)-1:0] feature_map_data,
    output reg  [NUM_KERNELS*2*((IMAGE_W-2)*(IMAGE_H-2)/4)-1:0] feature_argmax,
    output reg  [NUM_KERNELS*(IMAGE_W-2)*(IMAGE_H-2)-1:0]       feature_relu_mask,
    output wire                                  busy
);
    localparam integer MAP_W=IMAGE_W-2, MAP_H=IMAGE_H-2;
    localparam integer MAP_N=MAP_W*MAP_H;
    localparam integer POOL_N=MAP_N/4;
    localparam integer COUNT_W=(POOL_N<=2)?1:$clog2(POOL_N);
    localparam [1:0] S_IDLE=2'd0,S_FRAME=2'd1,S_OUTPUT=2'd2;
    localparam [1:0] E_ACCEPT=2'd0,E_WAIT=2'd1,E_PUSH=2'd2;
    reg [1:0] state, engine_state;
    reg [COUNT_W-1:0] pool_count;

    wire wg_frame_start_ready, wg_pixel_ready;
    wire wg_window_valid, wg_window_ready;
    wire [71:0] wg_window_pixels;
    wire [NUM_KERNELS-1:0] engine_window_ready;
    wire [NUM_KERNELS-1:0] engine_result_valid;
    wire [NUM_KERNELS*24-1:0] engine_results;
    reg  [NUM_KERNELS*24-1:0] result_hold;

    wire [NUM_KERNELS-1:0] pool_in_ready;
    wire [NUM_KERNELS-1:0] pool_out_valid, pool_out_last;
    wire [NUM_KERNELS*24-1:0] pool_out_data;
    wire [NUM_KERNELS*2-1:0] pool_out_argmax;
    wire [NUM_KERNELS*MAP_N-1:0] relu_mask_live;
    wire [NUM_KERNELS-1:0] relu_mask_done;
    wire all_engine_ready = &engine_window_ready;
    wire all_result_valid = &engine_result_valid;
    wire all_pool_in_ready = &pool_in_ready;
    wire all_pool_out_valid = &pool_out_valid;
    wire engine_window_fire = wg_window_valid && wg_window_ready;
    wire pool_output_fire = (state==S_FRAME) && all_pool_out_valid;
    wire pool_input_fire = (state==S_FRAME) && (engine_state==E_PUSH) && all_pool_in_ready;

    initial begin
        if (NUM_KERNELS<1 || IMAGE_W<4 || IMAGE_H<4 || (MAP_W%2)!=0 || (MAP_H%2)!=0)
            $error("V6 requires at least one kernel and an even convolution map");
    end

    assign busy = (state!=S_IDLE) || (|update_active);
    assign frame_start_ready = rst_n && (state==S_IDLE) && wg_frame_start_ready &&
                               (&kernel_usable) && !(|update_active) && !(|update_begin_valid);
    assign pixel_ready = rst_n && (state==S_FRAME) && wg_pixel_ready;
    assign wg_window_ready = (state==S_FRAME) && (engine_state==E_ACCEPT) && all_engine_ready;
    assign feature_map_valid = rst_n && (state==S_OUTPUT);

    cnn_window_generator_param #(.IMAGE_W(IMAGE_W),.IMAGE_H(IMAGE_H)) window_gen (
        .clk(clk),.rst_n(rst_n),
        .frame_start_valid(frame_start_valid && frame_start_ready),
        .frame_start_ready(wg_frame_start_ready),
        .pixel_valid(pixel_valid && (state==S_FRAME)),
        .pixel_ready(wg_pixel_ready),.pixel_data(pixel_data),
        .window_valid(wg_window_valid),.window_ready(wg_window_ready),
        .window_pixels(wg_window_pixels),.window_row(),.window_col(),
        .window_last(),.frame_done(),.busy()
    );

    genvar k;
    generate for (k=0; k<NUM_KERNELS; k=k+1) begin: lane
        wire begin_valid_internal = update_begin_valid[k] && (state==S_IDLE) && wg_frame_start_ready;
        wire begin_ready_internal;
        wire signed [23:0] engine_result;
        wire pool_out_ready = pool_output_fire;

        assign update_begin_ready[k] = rst_n && (state==S_IDLE) && wg_frame_start_ready && begin_ready_internal;
        assign engine_results[k*24 +: 24] = engine_result;

        conv_engine engine (
            .clk(clk),.rst_n(rst_n),
            .update_begin_valid(begin_valid_internal),
            .update_begin_ready(begin_ready_internal),
            .wr_valid(wr_valid[k]),.wr_ready(wr_ready[k]),
            .wr_addr(wr_addr[k*4 +: 4]),.wr_data(wr_data[k*8 +: 8]),
            .wr_addr_valid(wr_addr_valid[k]),.wr_error(wr_error[k]),
            .update_commit_valid(update_commit_valid[k]),
            .update_commit_ready(update_commit_ready[k]),
            .update_active(update_active[k]),.kernel_usable(kernel_usable[k]),
            .train_rd_addr(train_rd_addr),
            .train_rd_data(train_rd_data[k*8 +: 8]),
            .window_valid(engine_window_fire),
            .window_ready(engine_window_ready[k]),
            .window_pixels(wg_window_pixels),.busy(),
            .result_valid(engine_result_valid[k]),.result(engine_result)
        );

        cnn_activation_pool_stream #(.DATA_W(24),.MAP_W(MAP_W),.MAP_H(MAP_H)) post_conv (
            .clk(clk),.rst_n(rst_n),
            .in_valid(pool_input_fire),.in_ready(pool_in_ready[k]),
            .in_data($signed(result_hold[k*24 +: 24])),
            .out_valid(pool_out_valid[k]),.out_ready(pool_out_ready),
            .out_data(pool_out_data[k*24 +: 24]),
            .out_argmax(pool_out_argmax[k*2 +: 2]),
            .out_last(pool_out_last[k]),
            .relu_mask_frame(relu_mask_live[k*MAP_N +: MAP_N]),
            .relu_mask_frame_valid(relu_mask_done[k])
        );
    end endgenerate

    // Stage17 V11: feature payload is stored in four M10K banks, not in the
    // 16,224-bit packed register bus. The packed bus is intentionally zero in
    // this mode; all V11 feature consumers use feature_rd_index/data instead.
    // Default mode keeps exactly the earlier packed V6 interface for standalone
    // V6 testbenches and older designs.
    generate if (FEATURE_BRAM) begin : BRAM_FEATURES
        wire bank_frame_valid;
        cnn_v11_feature_bram #(.LANES(NUM_KERNELS),.POOL_N(POOL_N)) feature_ram (
            .clk(clk),.rst_n(rst_n),
            .frame_start((state==S_IDLE) && frame_start_valid && frame_start_ready),
            .write_en(pool_output_fire),.last_write(&pool_out_last),
            .write_addr(pool_count),.write_data(pool_out_data),
            .read_index(feature_rd_index),.read_data(feature_rd_data),
            .frame_valid(bank_frame_valid)
        );
        assign feature_map_data='0;
    end else begin : LEGACY_PACKED_FEATURES
        reg [NUM_KERNELS*POOL_N*24-1:0] feature_map_regs;
        assign feature_map_data=feature_map_regs;
        assign feature_rd_data = (feature_rd_index<NUM_KERNELS*POOL_N) ?
            $signed(feature_map_regs[feature_rd_index*24 +:24]) : 24'sd0;
        genvar feature_lane,feature_slot;
        for(feature_lane=0;feature_lane<NUM_KERNELS;feature_lane=feature_lane+1) begin : FEATURE_LANE
            for(feature_slot=0;feature_slot<POOL_N;feature_slot=feature_slot+1) begin : FEATURE_SLOT
                always @(posedge clk or negedge rst_n) begin
                    if (!rst_n) feature_map_regs[(feature_lane*POOL_N+feature_slot)*24 +:24] <= 24'd0;
                    else if ((state==S_IDLE) && frame_start_valid && frame_start_ready)
                        feature_map_regs[(feature_lane*POOL_N+feature_slot)*24 +:24] <= 24'd0;
                    else if (pool_output_fire && (pool_count==COUNT_W'(feature_slot)))
                        feature_map_regs[(feature_lane*POOL_N+feature_slot)*24 +:24] <= pool_out_data[feature_lane*24 +:24];
                end
            end
        end
    end endgenerate

    // Argmax is only 1,352 bits for V11, and Conv Backward consumes it as a
    // complete frame; retain its original packed interface for this stage.
    genvar arg_lane,arg_slot;
    generate for(arg_lane=0;arg_lane<NUM_KERNELS;arg_lane=arg_lane+1) begin : ARG_LANE
        for(arg_slot=0;arg_slot<POOL_N;arg_slot=arg_slot+1) begin : ARG_SLOT
            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) feature_argmax[(arg_lane*POOL_N+arg_slot)*2 +:2] <= 2'd0;
                else if ((state==S_IDLE) && frame_start_valid && frame_start_ready)
                    feature_argmax[(arg_lane*POOL_N+arg_slot)*2 +:2] <= 2'd0;
                else if (pool_output_fire && (pool_count==COUNT_W'(arg_slot)))
                    feature_argmax[(arg_lane*POOL_N+arg_slot)*2 +:2] <= pool_out_argmax[arg_lane*2 +:2];
            end
        end
    end endgenerate

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            engine_state <= E_ACCEPT;
            pool_count <= '0;
            result_hold <= '0;
            feature_relu_mask <= '0;
        end else begin
            case (state)
                S_IDLE: begin
                    if (frame_start_valid && frame_start_ready) begin
                        state <= S_FRAME;
                        engine_state <= E_ACCEPT;
                        pool_count <= '0;
                        feature_relu_mask <= '0;
                    end
                end
                S_FRAME: begin
                    case (engine_state)
                        E_ACCEPT: if (engine_window_fire) engine_state <= E_WAIT;
                        E_WAIT: if (all_result_valid) begin
                            result_hold <= engine_results;
                            engine_state <= E_PUSH;
                        end
                        E_PUSH: if (pool_input_fire) engine_state <= E_ACCEPT;
                        default: engine_state <= E_ACCEPT;
                    endcase
                    if (pool_output_fire) begin
                        if (&pool_out_last) begin
                            feature_relu_mask <= relu_mask_live;
                            state <= S_OUTPUT;
                        end else
                            pool_count <= pool_count + 1'b1;
                    end
                end
                S_OUTPUT: if (feature_map_ready) state <= S_IDLE;
                default: state <= S_IDLE;
            endcase
        end
    end

`ifndef SYNTHESIS
    // Engines launched together must complete together. Signal simulation failure
    // if a future change breaks lockstep. No such assertions in synthesized RTL.
    always @(posedge clk) begin
        if (rst_n && (state==S_FRAME) && (engine_state==E_WAIT) &&
            (|engine_result_valid) && !(&engine_result_valid))
            $fatal(1,"V6 engine result_valid skew: %b",engine_result_valid);
        if (rst_n && pool_output_fire && (pool_out_last != {NUM_KERNELS{pool_out_last[0]}}))
            $fatal(1,"V6 pool LAST skew");
    end
`endif
endmodule
