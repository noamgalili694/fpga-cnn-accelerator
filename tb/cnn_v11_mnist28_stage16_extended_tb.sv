`timescale 1ns/1ps
// Stage16: autonomous TRAIN CSR 0x140, validation on never-trained images.
// Python golden is checked at every step (pred/update) and periodically all banks.
// Stage16 settings come from vectors/stage16_config.mem, not hardcoded limits.
module cnn_v11_mnist28_stage16_extended_tb;
    reg clk=0; always #10 clk=~clk;
    reg rst_n=0;
    reg [8:0] avs_address=0;
    reg avs_write=0,avs_read=0;
    reg [31:0] avs_writedata=0;
    wire [31:0] avs_readdata;
    cnn_v11_mnist28_classifier_avalon dut(
        .clk(clk),.rst_n(rst_n),.avs_address(avs_address),
        .avs_write(avs_write),.avs_read(avs_read),
        .avs_writedata(avs_writedata),.avs_readdata(avs_readdata));
    reg [31:0] img_words[0:195];
    reg [7:0] kernel_weights[0:35],fc_weights[0:6759];
    reg [31:0] biases[0:9];
    reg [7:0] gold_fc[0:6759],gold_kernel[0:35];
    reg [31:0] gold_bias[0:9];
    reg [47:0] gold_scores[0:9];
    reg [7:0] one_byte[0:0];
    reg [31:0] rd,lo,hi,stat;
    integer z,k,polls,correct,updates,cycles,initial_count,ep,j,step_idx;
    integer histogram[0:9];
    integer correct_for_epoch[0:3];
    reg [31:0] stage_cfg[0:3];
    integer ntrain,nval,nepochs,checkpoint_every;
    integer p_count=0,w_count=0,q_count=0;
    integer p_base,w_base,q_base;
    string fn;
    string mode_name;
    integer joint_mode;
    integer conv_bp_launches=0;
    always @(posedge clk) if(rst_n && dut.cb_start_pulse) begin
        if(!dut.conv_update_enable)
            $fatal(1,"Stage16 frozen training unexpectedly started Conv Backward");
        conv_bp_launches=conv_bp_launches+1;
    end
    always @(posedge clk) if(rst_n) begin
        if(dut.conv_pool.pixel_valid && dut.conv_pool.pixel_ready) p_count=p_count+1;
        if(dut.conv_pool.core.wg_window_valid && dut.conv_pool.core.wg_window_ready)w_count=w_count+1;
        if(dut.conv_pool.core.pool_output_fire)q_count=q_count+1;
    end
    task automatic wr(input [8:0] addr,input [31:0] data);
        begin
            @(negedge clk);avs_address=addr;avs_writedata=data;avs_write=1;
            @(negedge clk);avs_write=0;avs_address=0;avs_writedata=0;
        end
    endtask
    task automatic rdcsr(input [8:0] addr,output [31:0] value);
        begin
            @(negedge clk);avs_address=addr;avs_read=1;
            #1 value=avs_readdata;
            @(negedge clk);avs_read=0;avs_address=0;
        end
    endtask
    task automatic upload_image(input string prefix);
        integer j;
        begin
            fn=$sformatf("vectors/%s_image.mem",prefix);
            $readmemh(fn,img_words);
            for(j=0;j<196;j=j+1)wr(9'h040+j,img_words[j]);
            rdcsr(9'h002,rd);
            if((rd & 32'hC)!=32'hC || (rd & 32'h11)!=0)
                $fatal(1,"Stage6 image not ready prefix=%s status=%08X",prefix,rd);
        end
    endtask
    task automatic init_weights;
        integer j,t;
        begin
            $readmemh("vectors/kernel_weights.mem",kernel_weights);
            $readmemh("vectors/classifier_weights.mem",fc_weights);
            $readmemh("vectors/classifier_biases.mem",biases);
            for(t=0;t<4;t=t+1)begin
                wr(9'h010,t);wr(9'h011,1);
                for(j=0;j<9;j=j+1)wr(9'h012,(j<<8)|kernel_weights[t*9+j]);
                wr(9'h013,1);
            end
            for(j=0;j<6760;j=j+1)begin
                wr(9'h110,j);wr(9'h111,fc_weights[j]);
            end
            for(j=0;j<10;j=j+1)begin
                wr(9'h112,j);wr(9'h113,biases[j]);
            end
            rdcsr(9'h118,rd);
            if(rd[2])$fatal(1,"FC init error=%08X",rd);
            $display("[S6 INIT] 6806 parameters loaded through Avalon");
        end
    endtask
    task automatic eval_sample(input integer sample,input integer epoch,output integer matched);
        integer j,iter;
        reg [7:0] expected_digit[0:0];
        reg [7:0] eval_label[0:0];
        begin
            fn=$sformatf("s16_val%0d",sample);
            upload_image(fn);
            // Epoch-specific independent oracle; no padded-string ternary.
            fn=$sformatf("vectors/s16_%s_epoch%0d_val%0d_scores.mem",mode_name,epoch,sample);
            $readmemh(fn,gold_scores);
            fn=$sformatf("vectors/s16_%s_epoch%0d_val%0d_digit.mem",mode_name,epoch,sample);
            $readmemh(fn,expected_digit);
            fn=$sformatf("vectors/s16_val%0d_label.mem",sample);
            $readmemh(fn,eval_label);
            p_base=p_count;w_base=w_count;q_base=q_count;
            wr(9'h001,1);
            iter=0;
            begin : EVAL_WAIT_CORE
                forever begin
                    if(dut.conv_pool.fc_frame_done) disable EVAL_WAIT_CORE;
                    @(negedge clk);
                    iter=iter+1;
                    if(iter>26000)$fatal(1,"Eval frontend timed out sample=%0d",sample);
                end
            end
            iter=0;
            begin : EVAL_WAIT_FC_BUSY
                forever begin
                    rdcsr(9'h118,stat);
                    if(stat[2])$fatal(1,"Eval FC error=%08X",stat);
                    if(stat[0])disable EVAL_WAIT_FC_BUSY;
                    iter=iter+1;
                    if(iter>200)$fatal(1,"Eval FC never started");
                end
            end
            iter=0;
            begin : EVAL_WAIT_FC_END
                forever begin
                    rdcsr(9'h118,stat);
                    if(stat[2])$fatal(1,"Eval FC error=%08X",stat);
                    if(stat[1] && !stat[0])disable EVAL_WAIT_FC_END;
                    iter=iter+1;
                    if(iter>8000)$fatal(1,"Eval FC never finished");
                end
            end
            if(p_count-p_base !=784 || w_count-w_base !=676 || q_count-q_base !=169)
                $fatal(1,"Stage6 EVAL bad handshakes p=%0d w=%0d q=%0d",p_count-p_base,w_count-w_base,q_count-q_base);
            for(j=0;j<10;j=j+1)begin
                wr(9'h114,j);
                rdcsr(9'h115,lo);rdcsr(9'h116,hi);
                if({hi[15:0],lo}!==gold_scores[j])
                    $fatal(1,"EVAL golden score mismatch epoch=%0d sample=%0d class=%0d",epoch,sample,j);
            end
            rdcsr(9'h117,rd);
            if(rd!={24'd0,expected_digit[0]})
                $fatal(1,"EVAL digit mismatch epoch=%0d sample=%0d rtl=%0d golden=%0d",epoch,sample,rd,expected_digit[0]);
            matched=(rd==eval_label[0]);
            histogram[rd]=histogram[rd]+1;
            $display("[S16 VAL] epoch=%0d index=%0d label=%0d predicted=%0d correct=%0d 10 scores GOLDEN PASS",epoch,sample,eval_label[0],rd,matched);
        end
    endtask
    task automatic readback_weights(input integer sample);
        integer j,changed,fc_endpoints,conv_endpoints,bias_endpoints;
        begin
            fc_endpoints=0;conv_endpoints=0;bias_endpoints=0;
            fn=$sformatf("vectors/s16_%s_checkpoint%0d_fc.mem",mode_name,sample);$readmemh(fn,gold_fc);
            fn=$sformatf("vectors/s16_%s_checkpoint%0d_bias.mem",mode_name,sample);$readmemh(fn,gold_bias);
            fn=$sformatf("vectors/s16_%s_checkpoint%0d_conv.mem",mode_name,sample);$readmemh(fn,gold_kernel);
            changed=0;
            for(j=0;j<6760;j=j+1)begin
                wr(9'h110,j);rdcsr(9'h137,rd);
                if(rd!=={{24{gold_fc[j][7]}},gold_fc[j]})
                    $fatal(1,"FC weight mismatch train=%0d weight=%0d rtl=%08X expected=%02X",sample,j,rd,gold_fc[j]);
                if(gold_fc[j]==8'h7f || gold_fc[j]==8'h80)fc_endpoints=fc_endpoints+1;
            end
            for(j=0;j<10;j=j+1)begin
                wr(9'h112,j);rdcsr(9'h138,rd);
                if(rd!==gold_bias[j])$fatal(1,"Bias mismatch train=%0d index=%0d",sample,j);
                if(gold_bias[j]==32'h7fffffff || gold_bias[j]==32'h80000000)bias_endpoints=bias_endpoints+1;
            end
            for(j=0;j<36;j=j+1)begin
                wr(9'h13A,j);rdcsr(9'h139,rd);
                if(rd!=={{24{gold_kernel[j][7]}},gold_kernel[j]})
                    $fatal(1,"Conv weight mismatch train=%0d index=%0d",sample,j);
                if(gold_kernel[j]==8'h7f || gold_kernel[j]==8'h80)conv_endpoints=conv_endpoints+1;
            end
            $display("[S16 READBACK] step=%0d 6806 params MATCH PYTHON; INT8 endpoints FC=%0d/6760 CONV=%0d/36 bias32=%0d/10",
                     sample,fc_endpoints,conv_endpoints,bias_endpoints);
        end
    endtask
    task automatic auto_train_sample(input integer sample);
        integer iter;
        reg [7:0] label[0:0];
        reg [7:0] expected_pred[0:0];
        reg [7:0] expected_update[0:0];
        reg [7:0] train_image_index[0:0];
        integer sample_idx;
        begin
            fn=$sformatf("vectors/s16_%s_step%0d_image_index.mem",mode_name,sample);
            $readmemh(fn,train_image_index);
            sample_idx=train_image_index[0];
            if(sample_idx<0 || sample_idx>=ntrain)$fatal(1,"Invalid TRAIN image index %0d at step %0d",sample_idx,sample);
            fn=$sformatf("s16_train%0d",sample_idx);
            upload_image(fn);
            fn=$sformatf("vectors/s16_train%0d_label.mem",sample_idx);$readmemh(fn,label);
            fn=$sformatf("vectors/s16_%s_step%0d_prediction.mem",mode_name,sample);$readmemh(fn,expected_pred);
            fn=$sformatf("vectors/s16_%s_step%0d_update.mem",mode_name,sample);$readmemh(fn,expected_update);
            wr(9'h120,label[0]);
            wr(9'h140,1); // ONE autonomous train command. No other stage commands.
            iter=0;
            begin : AUTO_WAIT_BUSY
                forever begin
                    rdcsr(9'h141,stat);
                    if(stat[2])$fatal(1,"Automatic TRAIN error before busy=%08X",stat);
                    if(stat[0])disable AUTO_WAIT_BUSY;
                    iter=iter+1;
                    if(iter>100)$fatal(1,"Automatic TRAIN never became busy");
                end
            end
            iter=0;
            begin : AUTO_WAIT_DONE
                forever begin
                    rdcsr(9'h141,stat);
                    if(stat[2])$fatal(1,"Automatic TRAIN error sample=%0d status=%08X",sample,stat);
                    if(stat[1] && !stat[0])disable AUTO_WAIT_DONE;
                    iter=iter+1;
                    if(iter>170000)$fatal(1,"Automatic TRAIN timeout sample=%0d",sample);
                end
            end
            if(stat[3]!==expected_update[0][0])
                $fatal(1,"Update flag mismatch sample=%0d rtl=%b expected=%b",sample,stat[3],expected_update[0][0]);
            rdcsr(9'h146,rd);
            if(rd[3:0]!==expected_pred[0][3:0] || rd[7:4]!==label[0][3:0])
                $fatal(1,"Train snapshot mismatch sample=%0d RTL=%08X expected_digit=%0d label=%0d",sample,rd,expected_pred[0],label[0]);
            rdcsr(9'h142,rd);cycles=rd;
            rdcsr(9'h144,rd);
            if(rd!==sample+1)$fatal(1,"Completed TRAIN count %0d expected %0d",rd,sample+1);
            if(expected_update[0]!=0)updates=updates+1;
            rdcsr(9'h145,rd);
            if(rd!==updates)$fatal(1,"Updated TRAIN count %0d expected %0d",rd,updates);
            $display("[S16 TRAIN] step=%0d epoch=%0d image=%0d label=%0d prediction_before=%0d updated=%0d cycles=%0d PASS",
              sample,(sample/ntrain)+1,sample_idx,label[0],expected_pred[0],expected_update[0],cycles);
            if ((sample+1)%checkpoint_every == 0) readback_weights(sample);
        end
    endtask
    task automatic eval_all(input integer epoch);
        integer n,t;
        reg [31:0] counter_before, updates_before;
        begin
            rdcsr(9'h144,counter_before);
            rdcsr(9'h145,updates_before);
            correct=0;
            for(n=0;n<10;n=n+1)histogram[n]=0;
            for(n=0;n<nval;n=n+1)begin
                eval_sample(n,epoch,t);
                correct=correct+t;
            end
            correct_for_epoch[epoch]=correct;
            $display("[S16 EPOCH RESULT] epoch=%0d validation=%0d/%0d hist=%0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
              epoch,correct,nval,histogram[0],histogram[1],histogram[2],histogram[3],histogram[4],
              histogram[5],histogram[6],histogram[7],histogram[8],histogram[9]);
            rdcsr(9'h144,rd);
            if(rd!==counter_before)$fatal(1,"Evaluation changed TRAIN count");
            rdcsr(9'h145,rd);
            if(rd!==updates_before)$fatal(1,"Evaluation changed UPDATE count");
        end
    endtask
    initial begin
        // Separate vsim invocations guarantee independent reset, banks and counters.
        // Joint is enabled only via +STAGE16_JOINT; otherwise frozen control.
        $readmemh("vectors/stage16_config.mem",stage_cfg);
        ntrain=stage_cfg[0]; nval=stage_cfg[1];
        nepochs=stage_cfg[2]; checkpoint_every=stage_cfg[3];
        if(!((ntrain==20 && nval==10 && nepochs==1 && checkpoint_every==5) ||
             (ntrain==100 && nval==100 && nepochs==3 && checkpoint_every==25)))
            $fatal(1,"Stage16 config illegal: %0d %0d %0d %0d",ntrain,nval,nepochs,checkpoint_every);
        $display("[S16 CONFIG] train=%0d validation=%0d epochs=%0d checkpoint=%0d",
                 ntrain,nval,nepochs,checkpoint_every);
        joint_mode=$test$plusargs("STAGE16_JOINT") ? 1 : 0;
        mode_name=joint_mode ? "joint" : "frozen";
        $display("[S16 ARM] starting mode=%s (joint=%0d)",mode_name,joint_mode);
        repeat(5)@(negedge clk);rst_n=1;
        rdcsr(9'h143,rd);
        if(rd!==32'h4D4E3136)$fatal(1,"Stage16 retained Stage6 MN16 ID mismatch %08X",rd);
        $display("[S16 ID] MN16 validated; production RTL unchanged from Stage14");
        init_weights();
        rdcsr(9'h148,rd);
        if(rd!==32'd1)$fatal(1,"Stage16 CSR reset default must be joint=1");
        wr(9'h148,joint_mode); // Only variable in this controlled ablation.
        rdcsr(9'h148,rd);
        if(rd!==joint_mode)$fatal(1,"Stage16 Conv update CSR=%0d expected %0d",rd,joint_mode);
        $display("[S16 CSR] mode=%s conv_update_enable=%0d PASS",mode_name,rd);
        updates=0;
        eval_all(0);
        for(ep=0;ep<nepochs;ep=ep+1)begin
            for(k=0;k<ntrain;k=k+1)auto_train_sample(ep*ntrain+k);
            eval_all(ep+1);
            readback_weights((ep+1)*ntrain-1); // EVAL must not modify parameters.
            $display("[S16 EPOCH VERIFIED] mode=%s epoch=%0d trained=%0d updates=%0d validation_correct=%0d/%0d",
                  mode_name,ep+1,(ep+1)*ntrain,updates,correct_for_epoch[ep+1],nval);
        end
        rdcsr(9'h144,rd);
        if(rd!==ntrain*nepochs)$fatal(1,"Expected %0d TRAIN completions, got %0d",ntrain*nepochs,rd);
        rdcsr(9'h145,rd);
        if(rd!==updates)$fatal(1,"Expected %0d TRAIN updates, got %0d",updates,rd);
        if(joint_mode && conv_bp_launches!==updates)
            $fatal(1,"Joint mode: Conv Backward launches=%0d, updates=%0d",conv_bp_launches,updates);
        if(!joint_mode && conv_bp_launches!==0)
            $fatal(1,"Frozen mode: Conv Backward was launched %0d times",conv_bp_launches);
        for(ep=0;ep<=nepochs;ep=ep+1)
            $display("[S16 ACCURACY] mode=%s epoch=%0d correct=%0d total=%0d",mode_name,ep,correct_for_epoch[ep],nval);
        $display("[S16 ARM SUMMARY] mode=%s train=%0d validation=%0d epochs=%0d updates=%0d conv_bp_launches=%0d",
                 mode_name,ntrain,nval,nepochs,updates,conv_bp_launches);
        $display("CNN V11 STAGE16 %s EXTENDED TRAINING GOLDEN: ALL CHECKS PASSED",mode_name);
        $display("Accuracy is observed, NOT asserted. Synthetic fixture is NOT MNIST.");
        $finish;
    end
endmodule
