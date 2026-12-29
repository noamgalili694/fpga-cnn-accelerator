onerror {return -code error "V12 pool equivalence failure"}
vlib work
vmap work work
vlog -sv tb/reference/cnn_maxpool2x2_stream_v11_reference.sv reference_v10/cnn_maxpool2x2_stream.sv tb/v12_forward_pool_equiv_tb.sv
vsim -voptargs=+acc work.v12_forward_pool_equiv_tb
run -all
