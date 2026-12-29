`timescale 1ns/1ps
// CNN V4 - one signed MAC for all 3x3 kernel gradients (no additional per-tap multipliers).
// Input: row-major dL/dConv stream from cnn_backward_v4, indices 0..MAP_N-1.
// Image: packed row-major signed INT8, image_data[8*i +: 8] = pixel i.
// Kernel gradient: G[t] = SUM_{r,c} dConv[r,c] * image[r+t/3,c+t%3].
// Output: nine signed GRAD_OUT_W lanes, tap0 in bits [GRAD_OUT_W-1:0].
// Each accepted stream value drives NINE taps, with three pipeline cycles per tap.
// Timing V4 fix: split pixel selection, multiply/accumulator read,
// and accumulation/write into distinct clock cycles. One multiplier, one adder.
// This breaks tap_index -> image select -> multiply -> accumulator mux -> adder.
// Throughput decreases (3 cycles per tap vs 1) to close timing at 50 MHz.
// A complete output is HELD until out_valid && out_ready; no new frame is
// accepted during output stall. Bad index/last locks engine until reset.
module cnn_gradient_engine_v4 #(
    parameter integer IMG_W = 6,
    parameter integer IMG_H = 6,
    parameter integer GRAD_IN_W = 32,
    parameter integer GRAD_OUT_W = 48,
    parameter integer HOLD_IMAGE=1 // 0 only for stable external image throughout engine
)(
    input  wire                              clk,
    input  wire                              rst_n,
    input  wire [IMG_W*IMG_H*8-1:0]          image_data,
    input  wire                              in_valid,
    output wire                              in_ready,
    input  wire signed [GRAD_IN_W-1:0]       in_grad,
    input  wire [(((IMG_W-2)*(IMG_H-2)<=2)?1:$clog2((IMG_W-2)*(IMG_H-2)))-1:0] in_index,
    input  wire                              in_last,
    output wire                              out_valid,
    input  wire                              out_ready,
    output wire [9*GRAD_OUT_W-1:0]           out_gradients,
    output wire                              busy,
    output reg                               frame_done,
    output reg                               protocol_error
);
    localparam integer MAP_W = IMG_W-2;
    localparam integer MAP_H = IMG_H-2;
    localparam integer MAP_N = MAP_W*MAP_H;
    localparam integer IDX_W = (MAP_N<=2)?1:$clog2(MAP_N);
    localparam integer ROW_W = (MAP_H<=2)?1:$clog2(MAP_H);
    localparam integer COL_W = (MAP_W<=2)?1:$clog2(MAP_W);
    localparam integer PIX_W = (IMG_W*IMG_H<=2)?1:$clog2(IMG_W*IMG_H);
    localparam [2:0] S_ACCEPT=3'd0, S_PIXEL=3'd1,
                     S_PRODUCT=3'd2, S_ACC=3'd3,
                     S_RESULT=3'd4, S_FAULT=3'd5;

    reg [2:0] state;
    reg [IDX_W-1:0] expected_index;
    reg [IDX_W-1:0] map_index_q;
    // Synthesis-friendly address generation: row/column track the next
    // expected stream index. This removes 32-bit /MAP_W and %MAP_W logic
    // from the pixel address path (MAP_W=26 for MNIST28).
    reg [ROW_W-1:0] next_row, map_row_q;
    reg [COL_W-1:0] next_col, map_col_q;
    reg [3:0] tap_index;
    reg signed [GRAD_IN_W-1:0] delta_q;
    reg signed [GRAD_OUT_W-1:0] accum [0:8];
    reg signed [7:0] pixel_q;
    reg signed [GRAD_OUT_W-1:0] product_q;
    reg signed [GRAD_OUT_W-1:0] selected_acc_q;

    // Tap offset is constant for each 3x3 position; no /3 or %3 dividers.
    reg [PIX_W-1:0] tap_pixel_offset;
    always @* begin
        case(tap_index)
            4'd0: tap_pixel_offset = PIX_W'(0);
            4'd1: tap_pixel_offset = PIX_W'(1);
            4'd2: tap_pixel_offset = PIX_W'(2);
            4'd3: tap_pixel_offset = PIX_W'(IMG_W);
            4'd4: tap_pixel_offset = PIX_W'(IMG_W + 1);
            4'd5: tap_pixel_offset = PIX_W'(IMG_W + 2);
            4'd6: tap_pixel_offset = PIX_W'(2*IMG_W);
            4'd7: tap_pixel_offset = PIX_W'(2*IMG_W + 1);
            4'd8: tap_pixel_offset = PIX_W'(2*IMG_W + 2);
            default: tap_pixel_offset = PIX_W'(0);
        endcase
    end
    // ROW/COL are derived from sequential stream order. The multiplication
    // below uses a constant IMG_W and is truncated to the valid pixel width.
    wire [PIX_W-1:0] image_pixel_index =
        PIX_W'((map_row_q * IMG_W) + map_col_q + tap_pixel_offset);
    wire [IMG_W*IMG_H*8-1:0] image_mux_source;
    generate if (HOLD_IMAGE) begin : OPTIONAL_ENGINE_IMAGE_SNAPSHOT
        reg [IMG_W*IMG_H*8-1:0] image_q;
        always @(posedge clk or negedge rst_n) begin
            if(!rst_n) image_q<=0;
            else if (state==S_ACCEPT && in_valid && in_ready && expected_index==0 &&
                     in_index==expected_index && in_last==(expected_index==MAP_N-1))
                image_q<=image_data;
        end
        assign image_mux_source=image_q;
    end else begin : USE_STABLE_IMAGE
        assign image_mux_source=image_data;
    end endgenerate
    wire signed [7:0] selected_pixel = $signed(image_mux_source[8*image_pixel_index +: 8]);
    // The product is evaluated only for the registered pixel_q in S_PRODUCT.
    // Its expression is GRAD_OUT_W wide (signed), like the original datapath.
    wire signed [GRAD_OUT_W-1:0] product_comb = $signed(delta_q) * $signed(pixel_q);

    assign in_ready = rst_n && (state == S_ACCEPT);
    assign out_valid = rst_n && (state == S_RESULT);
    assign busy = rst_n && ((state != S_ACCEPT) || (expected_index != 0));
    genvar g;
    generate for (g=0;g<9;g=g+1) begin : PACK
        assign out_gradients[g*GRAD_OUT_W +: GRAD_OUT_W] = accum[g];
    end endgenerate

    initial begin
        if (IMG_W<4 || IMG_H<4 || GRAD_IN_W<2 ||
            GRAD_OUT_W < GRAD_IN_W+8+$clog2(MAP_N))
            $error("Gradient V4: dimensions or accumulator width invalid");
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_ACCEPT;
            expected_index <= {IDX_W{1'b0}};
            map_index_q <= {IDX_W{1'b0}};
            next_row <= {ROW_W{1'b0}};
            next_col <= {COL_W{1'b0}};
            map_row_q <= {ROW_W{1'b0}};
            map_col_q <= {COL_W{1'b0}};
            tap_index <= 4'd0;
            delta_q <= {GRAD_IN_W{1'b0}};
            pixel_q <= 8'sd0;
            product_q <= {GRAD_OUT_W{1'b0}};
            selected_acc_q <= {GRAD_OUT_W{1'b0}};
            frame_done <= 1'b0;
            protocol_error <= 1'b0;
            for(integer i=0;i<9;i=i+1) accum[i] <= {GRAD_OUT_W{1'b0}};
        end else begin
            frame_done <= 1'b0;
            case(state)
                S_ACCEPT: begin
                    if (in_valid && in_ready) begin
                        if ((in_index != expected_index) ||
                            (in_last != (expected_index==MAP_N-1))) begin
                            protocol_error <= 1'b1;
                            state <= S_FAULT;
                        end else begin
                            if (expected_index==0) begin
                                for(integer i=0;i<9;i=i+1) accum[i] <= {GRAD_OUT_W{1'b0}};
                            end
                            delta_q <= in_grad;
                            map_index_q <= expected_index;
                            map_row_q <= next_row;
                            map_col_q <= next_col;
                            tap_index <= 4'd0;
                            state <= S_PIXEL;
                        end
                    end
                end
                // Stage 1: index computation and 8-bit pixel mux ONLY.
                S_PIXEL: begin
                    pixel_q <= selected_pixel;
                    state <= S_PRODUCT;
                end
                // Stage 2: signed multiply and read of ONE accumulator ONLY.
                // These two RHS expressions operate in parallel, in the same cycle.
                S_PRODUCT: begin
                    product_q <= product_comb;
                    selected_acc_q <= accum[tap_index];
                    state <= S_ACC;
                end
                // Stage 3: one 48-bit add and a single indexed register write.
                // Both operands are registered and stable from the previous cycle.
                S_ACC: begin
                    accum[tap_index] <= selected_acc_q + product_q;
                    if (tap_index == 4'd8) begin
                        if (map_index_q == MAP_N-1) begin
                            state <= S_RESULT;
                        end else begin
                            expected_index <= expected_index+1'b1;
                            if (next_col == MAP_W-1) begin
                                next_col <= {COL_W{1'b0}};
                                next_row <= next_row + 1'b1;
                            end else next_col <= next_col + 1'b1;
                            state <= S_ACCEPT;
                        end
                    end else begin
                        tap_index <= tap_index+1'b1;
                        state <= S_PIXEL;
                    end
                end
                S_RESULT: begin
                    if(out_valid && out_ready) begin
                        frame_done <= 1'b1;
                        expected_index <= {IDX_W{1'b0}};
                        next_row <= {ROW_W{1'b0}};
                        next_col <= {COL_W{1'b0}};
                        state <= S_ACCEPT;
                    end
                end
                S_FAULT: begin
                    state <= S_FAULT; // deliberate sticky fault, reset required
                end
                default: state <= S_FAULT;
            endcase
        end
    end
endmodule
