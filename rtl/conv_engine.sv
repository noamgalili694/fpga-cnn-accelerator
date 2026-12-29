module conv_engine (
    input  logic               clk,
    input  logic               rst_n,

    // Atomic kernel update protocol (Begin -> 9 writes -> Commit)
    input  logic               update_begin_valid,
    output logic               update_begin_ready,
    input  logic               wr_valid,
    output logic               wr_ready,
    input  logic [3:0]         wr_addr,
    input  logic signed [7:0]  wr_data,
    output logic               wr_addr_valid,
    output logic               wr_error,
    input  logic               update_commit_valid,
    output logic               update_commit_ready,
    output logic               update_active,
    output logic               kernel_usable,

    // One 3x3 pixel window per accepted transaction
    input  logic [3:0]         train_rd_addr,
    output logic signed [7:0]  train_rd_data,
    input  logic               window_valid,
    output logic               window_ready,
    input  logic [71:0]        window_pixels,

    // Serial compute status and output
    output logic               busy,
    output logic               result_valid,
    output logic signed [23:0] result
);

    // Store pixels once per accepted window. The weights live only in
    // weight_bank; there is deliberately no second weights_reg here.
    logic [71:0] pixels_reg;
    logic window_accept;

    // Controller-to-MAC signals
    logic clear_acc;
    logic mac_valid;
    logic [3:0] pixel_index;

    // Weight-bank read interface
    logic signed [7:0] weight_data;
    logic rd_addr_valid;

    // Selected pixel
    logic signed [7:0] pixel_data;

    // ----------------------------------------
    // Window admission arbitration
    // ----------------------------------------
    // update_begin_valid takes priority over a new window, even on
    // the *same* edge when the old kernel is still marked usable.
    // The producer must hold window_valid/window_pixels while !ready.
    assign window_ready = rst_n && !busy && kernel_usable &&
                          !update_begin_valid;
    assign window_accept = window_valid && window_ready;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            pixels_reg <= '0;
        else if (window_accept)
            pixels_reg <= window_pixels;
    end

    // ----------------------------------------
    // Shared trainable weight bank
    // ----------------------------------------
    weight_bank weight_store (
        .clk                 (clk),
        .rst_n               (rst_n),
        .compute_busy        (busy),
        .update_begin_valid  (update_begin_valid),
        .update_begin_ready  (update_begin_ready),
        .wr_valid            (wr_valid),
        .wr_ready            (wr_ready),
        .wr_addr             (wr_addr),
        .wr_data             (wr_data),
        .wr_addr_valid       (wr_addr_valid),
        .wr_error            (wr_error),
        .update_commit_valid (update_commit_valid),
        .update_commit_ready (update_commit_ready),
        .rd_addr             (pixel_index),
        .train_rd_addr       (train_rd_addr),
        .train_rd_data       (train_rd_data),
        .rd_data             (weight_data),
        .rd_addr_valid       (rd_addr_valid),
        .update_active       (update_active),
        .kernel_usable       (kernel_usable)
    );

    // ----------------------------------------
    // Serial operand selection
    // ----------------------------------------
    // Pixel i is at bits [8*i +: 8], i = 0..8.
    // Matching weight i is read combinationally from the bank.
    assign pixel_data = $signed(pixels_reg[pixel_index*8 +: 8]);

    // ----------------------------------------
    // Existing three-state controller
    // ----------------------------------------
    conv_controller controller (
        .clk          (clk),
        .rst_n        (rst_n),
        .start        (window_accept),
        .valid_in     (1'b1), // all 9 pixels were captured at acceptance
        .clear_acc    (clear_acc),
        .mac_valid    (mac_valid),
        .pixel_index  (pixel_index),
        .busy         (busy),
        .result_valid (result_valid)
    );

    // ----------------------------------------
    // Existing single signed 8x8 MAC
    // ----------------------------------------
    mac_unit mac (
        .clk       (clk),
        .rst_n     (rst_n),
        .valid_in  (mac_valid),
        .clear_acc (clear_acc),
        .data_in   (pixel_data),
        .weight_in (weight_data),
        .acc_out   (result)
    );

endmodule
