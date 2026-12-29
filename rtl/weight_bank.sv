module weight_bank (
    input  logic              clk,
    input  logic              rst_n,

    // The convolution engine is currently processing a window.
    input  logic              compute_busy,

    // Begin an atomic update transaction for the full 3x3 kernel.
    input  logic              update_begin_valid,
    output logic              update_begin_ready,

    // One signed 8-bit weight per accepted write transaction.
    input  logic              wr_valid,
    output logic              wr_ready,
    input  logic [3:0]        wr_addr,
    input  logic signed [7:0] wr_data,
    output logic              wr_addr_valid,
    output logic              wr_error,

    // Commit only after all 9 weights have been written.
    input  logic              update_commit_valid,
    output logic              update_commit_ready,

    // Combinational read: primarily used by the convolution MAC.
    input  logic [3:0]        rd_addr,
    input  logic [3:0]        train_rd_addr,
    output logic signed [7:0] train_rd_data,
    output logic signed [7:0] rd_data,
    output logic              rd_addr_valid,

    // Status: do not start a new window unless kernel_usable is 1.
    output logic              update_active,
    output logic              kernel_usable
);

    localparam int NUM_WEIGHTS = 9;

    logic signed [7:0] weights [0:NUM_WEIGHTS-1];
    logic [NUM_WEIGHTS-1:0] written_mask;
    logic kernel_initialized;

    logic begin_accept;
    logic write_accept;
    logic commit_accept;

    assign wr_addr_valid = (wr_addr < 4'd9);
    assign rd_addr_valid = (rd_addr < 4'd9);

    assign update_begin_ready = rst_n && !compute_busy && !update_active;

    // The write source must keep wr_valid/addr/data stable until handshake.
    // When commit is accepted, do not accept a write on the same edge.
    assign update_commit_ready = rst_n && update_active &&
                                 !compute_busy && (&written_mask);

    // A malformed write also handshakes, but is reported as an error.
    // This avoids deadlock when a sender holds valid until ready.
    assign wr_ready = rst_n && update_active && !compute_busy &&
                      !(update_commit_valid && update_commit_ready);

    assign wr_error = wr_valid && wr_ready && !wr_addr_valid;

    assign begin_accept  = update_begin_valid  && update_begin_ready;
    assign write_accept  = wr_valid            && wr_ready && wr_addr_valid;
    assign commit_accept = update_commit_valid && update_commit_ready;

    // Partial kernels must never be used for inference.
    assign kernel_usable = kernel_initialized && !update_active;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            update_active      <= 1'b0;
            kernel_initialized <= 1'b0;
            written_mask      <= '0;

            for (int i = 0; i < NUM_WEIGHTS; i = i + 1)
                weights[i] <= '0;
        end
        else begin
            if (begin_accept) begin
                update_active      <= 1'b1;
                kernel_initialized <= 1'b0;
                written_mask      <= '0;
            end
            else if (update_active) begin
                if (write_accept) begin
                    weights[wr_addr]      <= wr_data;
                    written_mask[wr_addr] <= 1'b1;
                end

                if (commit_accept) begin
                    update_active      <= 1'b0;
                    kernel_initialized <= 1'b1;
                end
            end
        end
    end

    // Asynchronous read. An invalid read address produces zero.
    // While update_active=1 the contents may be partially updated;
    // the top-level MUST block new convolution windows in that period.
    always_comb begin
        rd_data = '0;
        if (rd_addr_valid)
            rd_data = weights[rd_addr];
        train_rd_data = (train_rd_addr < 4'd9) ? weights[train_rd_addr] : 8'sd0;
    end

endmodule
