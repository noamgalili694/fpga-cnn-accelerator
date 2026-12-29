module conv_controller (
    input logic clk, rst_n, start, valid_in,
    output logic clear_acc, mac_valid,
    output logic [3:0] pixel_index,
    output logic busy, result_valid
);
    typedef enum logic [1:0] {S_IDLE = 2'b00, S_MAC = 2'b01, S_DONE = 2'b10} state_t;
    state_t state, next_state;
    always_comb begin
        next_state = state;
        case (state)
            S_IDLE: if (start) next_state = S_MAC;
            S_MAC: if (valid_in && pixel_index == 4'd8) next_state = S_DONE;
            S_DONE: next_state = S_IDLE;
            default: next_state = S_IDLE;
        endcase
    end
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            pixel_index <= 4'd0;
        end else begin
            state <= next_state;
            if (state == S_IDLE || state == S_DONE)
                pixel_index <= 4'd0;
            else if (state == S_MAC && valid_in && pixel_index < 4'd8)
                pixel_index <= pixel_index + 4'd1;
        end
    end
    assign clear_acc = (state == S_IDLE) && start;
    assign mac_valid = (state == S_MAC) && valid_in;
    assign busy = (state != S_IDLE);
    assign result_valid = (state == S_DONE);
endmodule
