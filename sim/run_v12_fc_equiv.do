onerror {return -code error "V12 FC equivalence failure"}
vlib work
vmap work work
vlog -sv tb/v12_altsyncram_model.sv rtl/cnn_v11_fc_serial.sv rtl/cnn_v12_fc_parallel.sv tb/v12_fc_parallel_equiv_tb.sv
vsim -voptargs=+acc work.v12_fc_parallel_equiv_tb
run -all
