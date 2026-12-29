`timescale 1ns/1ps
// CNN V11 Stage 1: 28x28 grayscale input, 4 trainable 3x3 convolution
// kernels, Leaky ReLU 1/2, 2x2 MaxPool. Full 676-feature output.
// NOT the complete classifier or training path yet.
// Simple single-clock Avalon-MM slave for ModelSim functional exploration.
// Addresses are 32-bit WORD offsets (Platform Designer byte base +4*address).
// No waitrequest; host must never issue commands while busy.
module cnn_v11_mnist28_avalon_forward #(parameter integer FEATURE_BRAM=0) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        train_active,
    input  wire [3:0]  train_begin_valid,
    input  wire [3:0]  train_wr_valid,
    input  wire [3:0]  train_commit_valid,
    input  wire [3:0]  train_tap,
    input  wire signed [7:0] train_wr_data,
    output wire [3:0] train_begin_ready,
    output wire [3:0] train_wr_ready,
    output wire [3:0] train_commit_ready,
    output wire signed [31:0] train_kernel_weights,
    input  wire [8:0]  avs_address,
    input  wire        avs_write,
    input  wire        avs_read,
    input  wire [31:0] avs_writedata,
    output reg  [31:0] avs_readdata,
    // Read-only on-chip feature port for the sequential FC.
    input  wire [9:0]  fc_feature_idx,
    output wire signed [23:0] fc_feature_data,
    output wire        fc_frame_done,
    output wire        fc_frame_ready,
    output wire        fc_frame_error,
    // Stage4 immutable read-only forward snapshot for conv backprop.
    output wire [6271:0] cb_image_data,
    output wire [1351:0] cb_argmax_data,
    output wire [2703:0] cb_relu_mask_data
);
    localparam integer W=28, H=28, NPIX=784, IMAGE_WORDS=196;
    localparam integer N_KERNELS=4, MAP_N=26*26, POOL_N=13*13;
    localparam integer FEAT_N=N_KERNELS*POOL_N;
    localparam integer MASK_N=N_KERNELS*MAP_N;
    localparam [8:0] A_ID=9'h000, A_CMD=9'h001, A_STATUS=9'h002,
          A_CYCLES=9'h003, A_FEATURE_IDX=9'h004, A_FEATURE=9'h005,
          A_ARGMAX=9'h006, A_MASK_IDX=9'h007, A_MASK=9'h008,
          A_KERNEL_SEL=9'h010, A_KERNEL_BEGIN=9'h011,
          A_KERNEL_WEIGHT=9'h012, A_KERNEL_COMMIT=9'h013,
          A_IMAGE_FIRST=9'h040, A_IMAGE_LAST=9'h103;
    localparam [2:0] S_IDLE=3'd0, S_START=3'd1,
                     S_PIXELS=3'd2, S_WAIT=3'd3;
    reg [2:0] state;
    reg [31:0] image_word [0:IMAGE_WORDS-1];
    reg [IMAGE_WORDS-1:0] words_written;
    wire image_complete=&words_written;
    reg [9:0] pixel_idx;
    reg [31:0] elapsed_cycles;
    reg done, error;
    reg [1:0] kernel_sel;
    reg [9:0] feature_idx;
    reg [11:0] mask_idx;

    reg [3:0] begin_pulse, wr_pulse, commit_pulse;
    reg [15:0] wr_addr_bus;
    reg [31:0] wr_data_bus;
    wire [3:0] begin_ready, wr_ready, commit_ready;
    wire [3:0] wr_addr_valid, wr_error, kernel_usable, update_active;

    wire frame_ready, pixel_ready, feat_valid, core_busy;
    wire [FEAT_N*24-1:0] feat_data_live;
    wire [FEAT_N*2-1:0] argmax_live;
    wire [MASK_N-1:0] mask_live;
    // OPT2: V6 owns the ONLY post-forward feature and metadata registers.
    // The V6 outputs remain stable after feature_map_valid until a new RUN.
    // The controller blocks a new frame while FC/BP/updates consume them.
    // CSR reads during an active, new RUN are not defined as old snapshots.
    wire [FEAT_N*24-1:0] features_saved = feat_data_live;
    wire [FEAT_N*2-1:0] argmax_saved = argmax_live;
    wire [MASK_N-1:0] masks_saved = mask_live;
    wire signed [23:0] core_feature_read_data;
    // For an Avalon write of FEATURE_IDX, prefetch the NEW index on the same
    // edge. Readback on the next negedge then sees the correctly registered
    // M10K value (the legacy CSR has no explicit waitrequest signal).
    wire csr_feature_idx_write = avs_write && avs_address==A_FEATURE_IDX;
    wire [9:0] bram_read_index = csr_feature_idx_write ? avs_writedata[9:0] :
        ((avs_read && avs_address==A_FEATURE) ? feature_idx : fc_feature_idx);
    assign fc_feature_data = FEATURE_BRAM ? core_feature_read_data :
        ((fc_feature_idx < FEAT_N) ? $signed(features_saved[fc_feature_idx*24 +:24]) : 24'sd0);
    assign fc_frame_done = done;
    assign fc_frame_ready = (state==S_IDLE) && image_complete && (&kernel_usable) &&
        !(|update_active) && !(|begin_pulse) && !(|wr_pulse) && !(|commit_pulse) && !core_busy;
    assign fc_frame_error = error;
    assign cb_argmax_data = argmax_saved;
    assign cb_relu_mask_data = masks_saved;
    genvar img_word_idx;
    generate for(img_word_idx=0;img_word_idx<IMAGE_WORDS;img_word_idx=img_word_idx+1) begin : CB_IMAGE_EXPORT
        assign cb_image_data[img_word_idx*32 +:32] = image_word[img_word_idx];
    end endgenerate
    wire frame_valid = (state == S_START);
    wire pixel_valid = (state == S_PIXELS);
    wire signed [7:0] pixel_data =
        $signed(image_word[pixel_idx[9:2]][pixel_idx[1:0]*8 +:8]);
    wire fmap_ready = (state==S_WAIT);
    wire take_pixel = pixel_valid && pixel_ready;

    cnn_v6_parallel_forward #(.IMAGE_W(W), .IMAGE_H(H), .NUM_KERNELS(N_KERNELS),
                              .FEATURE_BRAM(FEATURE_BRAM)) core (
        .clk(clk), .rst_n(rst_n),
        .feature_rd_index(bram_read_index),.feature_rd_data(core_feature_read_data),
        .train_rd_addr(train_tap),.train_rd_data(train_kernel_weights),
        .frame_start_valid(frame_valid),.frame_start_ready(frame_ready),
        .pixel_valid(pixel_valid), .pixel_ready(pixel_ready), .pixel_data(pixel_data),
        .update_begin_valid(train_active ? train_begin_valid : begin_pulse),.update_begin_ready(begin_ready),
        .wr_valid(train_active ? train_wr_valid : wr_pulse),.wr_ready(wr_ready),
        .wr_addr(train_active ? {4{train_tap}} : wr_addr_bus),
        .wr_data(train_active ? {4{train_wr_data}} : wr_data_bus),
        .wr_addr_valid(wr_addr_valid),.wr_error(wr_error),
        .update_commit_valid(train_active ? train_commit_valid : commit_pulse),.update_commit_ready(commit_ready),
        .update_active(update_active),.kernel_usable(kernel_usable),
        .feature_map_valid(feat_valid),.feature_map_ready(fmap_ready),
        .feature_map_data(feat_data_live),.feature_argmax(argmax_live),
        .feature_relu_mask(mask_live),.busy(core_busy)
    );

    assign train_begin_ready=begin_ready;
    assign train_wr_ready=wr_ready;
    assign train_commit_ready=commit_ready;

    // Bit 0: BUSY; bit 1: DONE; bit 2: all 196 image words received;
    // bit 3: all four 3x3 kernels ready; bit 4: sticky command ERROR.
    always @* begin
        avs_readdata=32'd0;
        if (avs_read) begin
            case (avs_address)
                A_ID:      avs_readdata=32'h4D4E3131; // ASCII "MN11"
                A_STATUS:  avs_readdata={27'd0,error,(&kernel_usable),image_complete,done,(state!=S_IDLE)};
                A_CYCLES:  avs_readdata=elapsed_cycles;
                A_FEATURE_IDX: avs_readdata={22'd0,feature_idx};
                A_FEATURE: if(feature_idx<FEAT_N)
                    avs_readdata= FEATURE_BRAM ? {{8{core_feature_read_data[23]}},core_feature_read_data} :
                      {{8{features_saved[(feature_idx*24)+23]}},features_saved[feature_idx*24 +:24]};
                A_ARGMAX: if(feature_idx<FEAT_N)
                    avs_readdata={30'd0,argmax_saved[feature_idx*2 +:2]};
                A_MASK_IDX: avs_readdata={20'd0,mask_idx};
                A_MASK: if(mask_idx<MASK_N)
                    avs_readdata={31'd0,masks_saved[mask_idx]};
                A_KERNEL_SEL: avs_readdata={30'd0,kernel_sel};
                default: begin
                    if (avs_address>=A_IMAGE_FIRST && avs_address<=A_IMAGE_LAST)
                        avs_readdata=image_word[avs_address-A_IMAGE_FIRST];
                end
            endcase
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE;
            pixel_idx<=0;
            done<=0;
            error<=0;
            elapsed_cycles<=0;
            words_written<=0;
            kernel_sel<=0;
            feature_idx<=0;
            mask_idx<=0;
            begin_pulse<=0;
            wr_pulse<=0;
            commit_pulse<=0;
            wr_addr_bus<=0;
            wr_data_bus<=0;
            for(integer i=0;i<IMAGE_WORDS;i=i+1) image_word[i]<=0;
        end else begin
            begin_pulse<=0;
            wr_pulse<=0;
            commit_pulse<=0;
            if(state!=S_IDLE)
                elapsed_cycles<=elapsed_cycles+1;
            case(state)
                S_IDLE: begin end
                S_START: if(frame_ready) state<=S_PIXELS;
                S_PIXELS: if(take_pixel) begin
                    if(pixel_idx==NPIX-1) state<=S_WAIT;
                    else pixel_idx<=pixel_idx+1'b1;
                end
                S_WAIT: if(feat_valid) begin
                    state<=S_IDLE;
                    done<=1'b1;
                end
                default: state<=S_IDLE;
            endcase
            if(avs_write) begin
                if(avs_address>=A_IMAGE_FIRST && avs_address<=A_IMAGE_LAST) begin
                    if(state!=S_IDLE) error<=1;
                    else begin
                        image_word[avs_address-A_IMAGE_FIRST]<=avs_writedata;
                        words_written[avs_address-A_IMAGE_FIRST]<=1;
                    end
                end else case(avs_address)
                    A_CMD: if(avs_writedata==32'd1 && state==S_IDLE &&
                               image_complete && (&kernel_usable) && !(|update_active) &&
                               !(|begin_pulse) && !(|wr_pulse) && !(|commit_pulse) && !core_busy) begin
                        done<=0;
                        words_written<=0; // require a fresh 784-pixel image for next run
                        pixel_idx<=0;
                        elapsed_cycles<=0;
                        state<=S_START;
                    end else error<=1;
                    A_FEATURE_IDX: feature_idx<=avs_writedata[9:0];
                    A_MASK_IDX: mask_idx<=avs_writedata[11:0];
                    A_KERNEL_SEL: if(state==S_IDLE && avs_writedata<4)
                        kernel_sel<=avs_writedata[1:0];
                        else error<=1;
                    A_KERNEL_BEGIN: if(state==S_IDLE && begin_ready[kernel_sel] &&
                                        !(|begin_pulse) && !(|wr_pulse) && !(|commit_pulse))
                        begin_pulse[kernel_sel]<=1;
                        else error<=1;
                    A_KERNEL_WEIGHT: if(state==S_IDLE && wr_ready[kernel_sel] &&
                                         avs_writedata[11:8]<9 &&
                                         !(|begin_pulse) && !(|wr_pulse) && !(|commit_pulse)) begin
                        wr_addr_bus[kernel_sel*4 +:4]<=avs_writedata[11:8];
                        wr_data_bus[kernel_sel*8 +:8]<=avs_writedata[7:0];
                        wr_pulse[kernel_sel]<=1;
                    end else error<=1;
                    A_KERNEL_COMMIT: if(state==S_IDLE && commit_ready[kernel_sel] &&
                                         !(|begin_pulse) && !(|wr_pulse) && !(|commit_pulse))
                        commit_pulse[kernel_sel]<=1;
                        else error<=1;
                    default: error<=1;
                endcase
            end
        end
    end
endmodule
