module mac_unit (
    input logic clk, rst_n, valid_in, clear_acc,
    input logic signed [7:0] data_in, weight_in,
    output logic signed [23:0] acc_out
);
    logic signed [15:0] mult_data_weight;
    logic signed [23:0] mult_extended;
    assign mult_data_weight = data_in * weight_in;
    assign mult_extended = {{8{mult_data_weight[15]}}, mult_data_weight};
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) acc_out <= 24'sd0;
        else if (clear_acc) acc_out <= 24'sd0;
        else if (valid_in) acc_out <= acc_out + mult_extended;
    end
endmodule
