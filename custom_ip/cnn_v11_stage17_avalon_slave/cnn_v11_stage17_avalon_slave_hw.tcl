package require qsys
set_module_property NAME cnn_v11_stage17_avalon_slave
set_module_property DISPLAY_NAME "CNN V11 Stage17 MNIST28 autonomous trainable Avalon-MM"
set_module_property DESCRIPTION "CNN V11 MN16: 4 Conv, 676 features, 6760 FC weights, 10 biases; 9-bit WORD CSR map"
set_module_property VERSION 17.0
set_module_property GROUP "CNN Custom"
set_module_property INSTANTIATE_IN_SYSTEM_MODULE true
set_module_property EDITABLE false
set_module_property INTERNAL false
proc s17_synth_callback {entity_name} {
    add_fileset_file cnn_v11_stage17_avalon_slave.sv SYSTEM_VERILOG PATH cnn_v11_stage17_avalon_slave.sv
}
add_fileset QUARTUS_SYNTH QUARTUS_SYNTH s17_synth_callback "V11 Avalon adapter"
set_fileset_property QUARTUS_SYNTH TOP_LEVEL cnn_v11_stage17_avalon_slave
add_interface clock clock end
add_interface_port clock clk clk Input 1
add_interface reset reset end
set_interface_property reset associatedClock clock
set_interface_property reset synchronousEdges DEASSERT
add_interface_port reset rst_n reset_n Input 1
add_interface s0 avalon end
set_interface_property s0 associatedClock clock
set_interface_property s0 associatedReset reset
set_interface_property s0 addressUnits WORDS
set_interface_property s0 readLatency 0
set_interface_property s0 readWaitTime 0
set_interface_property s0 writeWaitTime 0
set_interface_property s0 timingUnits Cycles
set_interface_property s0 maximumPendingReadTransactions 0
set_interface_property s0 ENABLED true
add_interface_port s0 avs_s0_address address Input 9
add_interface_port s0 avs_s0_read read Input 1
add_interface_port s0 avs_s0_write write Input 1
add_interface_port s0 avs_s0_writedata writedata Input 32
add_interface_port s0 avs_s0_byteenable byteenable Input 4
add_interface_port s0 avs_s0_readdata readdata Output 32
add_interface_port s0 avs_s0_waitrequest waitrequest Output 1
