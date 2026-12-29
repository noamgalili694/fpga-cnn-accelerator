onerror {return -code error "V12 end-to-end GOLDEN regression FAILED"}
vlib work
vmap work work
vlog -sv +define+V10_EXPERIMENTAL_LEAKY \
  tb/v12_altsyncram_model.sv \
  reference_v10/cnn_activation_pool_stream.sv \
  reference_v10/cnn_maxpool2x2_stream.sv \
  reference_v10/cnn_relu_stream.sv \
  reference_v10/cnn_v6_parallel_forward.sv \
  reference_v10/cnn_window_generator_param.sv \
  reference_v10/conv_controller.sv \
  reference_v10/conv_engine.sv \
  reference_v10/mac_unit.sv \
  reference_v10/weight_bank.sv \
  reference_v10_backward/cnn_backward_gradient_v4.sv \
  reference_v10_backward/cnn_backward_v4.sv \
  reference_v10_backward/cnn_gradient_engine_v4.sv \
  reference_v10_backward/maxpool_backward.sv \
  reference_v10_backward/relu_backward.sv \
  rtl/cnn_v11_conv_backward_serial.sv \
  rtl/cnn_v11_fc_backward_serial.sv \
  rtl/cnn_v11_fc_serial.sv \
  rtl/cnn_v11_feature_bram.sv \
  rtl/cnn_v12_fc_parallel.sv \
  rtl/cnn_v11_mnist28_avalon_forward.sv \
  rtl/cnn_v11_mnist28_classifier_avalon.sv \
  rtl/cnn_v11_weight_update_serial.sv \
  rtl/de10_nano_cnn_v11_stage17_jtag_top.sv \
  tb/cnn_v11_mnist28_stage16_extended_tb.sv
vsim -voptargs=+acc work.cnn_v11_mnist28_stage16_extended_tb +STAGE16_JOINT
run -all
