`timescale 1ns/1ps
module cnn_v11_fc_backward_reuse_unit_tb;
    reg clk=0;
    always #10 clk=~clk;
    reg rst_n=0, start=0;
    reg [3:0] label=0;
    wire [3:0] score_idx,rival;
    wire [9:0] feature_idx;
    wire [9:0] grad_feature_idx;
    wire [12:0] weight_idx;
    reg signed [47:0] score_mem[0:2];
    reg signed [23:0] features[0:3];
    wire signed [23:0] shared_grad_feature = features[grad_feature_idx];
    reg signed [7:0] weights[0:11];
    wire signed [47:0] score_data=score_mem[score_idx];
    wire signed [23:0] feature_data=features[feature_idx];
    wire signed [7:0] weight_data=weights[weight_idx];
    reg [12:0] fc_grad_idx=0;
    reg [9:0] feat_grad_idx=0;
    reg [3:0] delta_idx=0;
    wire signed [31:0] fc_grad,feat_grad;
    wire signed [1:0] delta;
    wire update_needed,busy,done,error;
    wire [31:0] cycles;
    integer i;
    reg signed [31:0] expected_grad;
    cnn_v11_fc_backward_serial #(.FEATURES(4),.CLASSES(3),.NUM_WEIGHTS(12),.MARGIN(4),.REUSE_SHARED_FEATURES(1)) dut (
        .clk(clk),.rst_n(rst_n),.start(start),.label(label),
        .score_index(score_idx),.score_data(score_data),
        .feature_index(feature_idx),.feature_data(feature_data),
        .shared_grad_feature_index(grad_feature_idx),
        .shared_grad_feature_data(shared_grad_feature),
        .weight_index(weight_idx),.weight_data(weight_data),
        .grad_read_index(fc_grad_idx),.grad_read_data(fc_grad),
        .feature_grad_read_index(feat_grad_idx),.feature_grad_read_data(feat_grad),
        .delta_read_index(delta_idx),.delta_read_data(delta),
        .rival_class(rival),.update_needed(update_needed),
        .busy(busy),.done(done),.error(error),.backward_cycles(cycles)
    );
    task automatic issue_start(input [3:0] cls);
        begin
            @(negedge clk);label=cls;start=1;
            @(negedge clk);start=0;
        end
    endtask
    task automatic wait_done;
        integer j;
        begin
            j=0;
            while(!done) begin
                @(negedge clk);j=j+1;
                if(j>100) $fatal(1,"Timeout unit backward");
            end
        end
    endtask
    initial begin
        features[0]=3;features[1]=-2;features[2]=0;features[3]=5;
        for(i=0;i<12;i=i+1) weights[i]=0;
        for(i=0;i<4;i=i+1) begin
            weights[i]=i+1;
            weights[8+i]=i+5;
        end
        score_mem[0]=10;score_mem[1]=1;score_mem[2]=20;
        repeat(5) @(negedge clk);
        rst_n=1;
        issue_start(0);
        wait_done();
        if(error || !update_needed || rival!=2 || cycles!=17)
            $fatal(1,"Active control mismatch: error=%d update=%d rival=%d cycles=%d",error,update_needed,rival,cycles);
        for(i=0;i<3;i=i+1) begin
            delta_idx=i;#1;
            if(delta !== ((i==0) ? -2'sd1 : ((i==2) ? 2'sd1 : 2'sd0)))
                $fatal(1,"Bad dScore class=%0d value=%d",i,delta);
        end
        for(i=0;i<12;i=i+1) begin
            fc_grad_idx=i;#1;
            expected_grad=0;
            if(i<4) expected_grad=-$signed(features[i]);
            else if(i>=8) expected_grad=$signed(features[i-8]);
            if(fc_grad !== expected_grad)
                $fatal(1,"Bad FC dW index=%0d value=%d expected=%d",i,fc_grad,expected_grad);
        end
        for(i=0;i<4;i=i+1) begin
            feat_grad_idx=i;#1;
            if(feat_grad !== 32'sd4)
                $fatal(1,"Bad dFeature i=%0d value=%d",i,feat_grad);
        end
        $display("[UNIT ACTIVE] label=0 rival=2 margin violated; dScore/dW/dFeature PASS");
        score_mem[0]=100;
        issue_start(0);
        wait_done();
        if(error || update_needed || rival!=2)
            $fatal(1,"No-update control mismatch");
        for(i=0;i<12;i=i+1) begin
            fc_grad_idx=i;#1;
            if(fc_grad !== 32'sd0) $fatal(1,"Nonzero dW in satisfied-margin case");
        end
        for(i=0;i<4;i=i+1) begin
            feat_grad_idx=i;#1;
            if(feat_grad !== 32'sd0) $fatal(1,"Nonzero dFeature in satisfied-margin case");
        end
        $display("[UNIT NO-UPDATE] confident correct class: all gradients zero PASS");
        issue_start(3);
        wait_done();
        if(!error || busy) $fatal(1,"Invalid label was not rejected");
        $display("[UNIT INVALID] label outside 0..2 correctly rejected PASS");
        $display("CNN V11 STAGE17 FC BACKWARD SHARED-FEATURE UNIT: ALL CHECKS PASSED");
        $finish;
    end
endmodule
