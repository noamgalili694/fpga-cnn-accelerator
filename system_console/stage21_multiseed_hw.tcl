# CNN V11 Stage21: 200 MNIST x_train / 1000 heldout x_test / 3 shuffled epochs, frozen or joint.
# Reuses the *already programmed, validated Stage17 SOF*; no FPGA RTL changed.
# All TRAIN operations run in FPGA via CSR 0x140, not in Python/Tcl.
# Tcl 8.x / Quartus 18.1 System Console.
# Usage: set S21_ALLOW_REINITIALIZE 1; set S21_MODE frozen; source system_console/stage21_multiseed_hw.tcl

if {![info exists S21_ALLOW_REINITIALIZE] || $S21_ALLOW_REINITIALIZE != 1} {
    error "Stage21 overwrites all 6806 FPGA parameters. Set S21_ALLOW_REINITIALIZE 1 explicitly."
}
if {![info exists S21_MODE]} {set S21_MODE frozen}
if {$S21_MODE ne "frozen" && $S21_MODE ne "joint"} {error "S21_MODE must be frozen or joint"}
if {![info exists S21_SEED]} {set S21_SEED 0}
if {$S21_SEED ni {0 1 2}} {error "S21_SEED must be 0, 1 or 2"}
set S21_SHUFFLE_SEED [expr {20261227 + 100003*$S21_SEED}]
if {![info exists S21_BASE]} {set S21_BASE 0x1000}
if {![info exists S21_MASTER_INDEX]} {set S21_MASTER_INDEX 0}
if {![info exists S21_FULL_EPOCH_READBACK]} {set S21_FULL_EPOCH_READBACK 1}
if {![info exists S21_CHECKPOINT_READBACK]} {set S21_CHECKPOINT_READBACK 1}
set S21_ROOT [file dirname [file dirname [file normalize [info script]]]]
set S21_V [file join $S21_ROOT stage21_oracle "seed${S21_SEED}" vectors]
set S21_G [file join $S21_ROOT stage21_data "seed${S21_SEED}"]
set S21_RESULT_DIR [file join $S21_ROOT stage21_results "seed${S21_SEED}"]
set S21_MODE_PREFIX "s16_$S21_MODE"
if {!$S21_FULL_EPOCH_READBACK || !$S21_CHECKPOINT_READBACK} {error "Stage21 requires full epoch and checkpoint readback enabled"}

proc s21_read_hex {path expected} {
    if {![file isfile $path]} {error "Missing Golden file: $path"}
    set f [open $path r]
    set data [read $f]
    close $f
    set result {}
    foreach line [split [string trim $data] "\n"] {
        set value [string trim $line]
        if {$value eq ""} {continue}
        if {![regexp {^[0-9A-Fa-f]+$} $value]} {error "Bad hex word in $path: $value"}
        lappend result [expr 0x$value]
    }
    if {[llength $result] != $expected} {error "$path: expected $expected words; got [llength $result]"}
    return $result
}
proc s21_vec {rel length} {
    global S21_V
    return [s21_read_hex [file join $S21_V $rel] $length]
}
proc s21_gold {rel length} {
    global S21_G
    return [s21_read_hex [file join $S21_G $rel] $length]
}
proc s21_u32 {x} {return [expr {wide($x) & 0xFFFFFFFF}]}
proc s21_s32 {x} {
    set u [s21_u32 $x]
    return [expr {$u >= 0x80000000 ? $u - 0x100000000 : $u}]
}
proc s21_s8 {x} {
    set u [expr {$x & 255}]
    return [expr {$u >= 128 ? $u - 256 : $u}]
}
proc s21_assert {desc observed wanted} {
    if {$observed != $wanted} {
        error "$desc: observed=[format 0x%X $observed] expected=[format 0x%X $wanted]"
    }
}
proc s21_wr {word value} {
    global S21_MP S21_BASE
    if {$word < 0 || $word > 0x1FF} {error "CSR word address out of range: $word"}
    master_write_32 $S21_MP [expr {$S21_BASE + 4*$word}] [s21_u32 $value]
}
proc s21_rd {word} {
    global S21_MP S21_BASE
    if {$word < 0 || $word > 0x1FF} {error "CSR word address out of range: $word"}
    return [s21_u32 [lindex [master_read_32 $S21_MP [expr {$S21_BASE + 4*$word}] 1] 0]]
}
proc s21_record {args} {
    global S21_LOG
    set line [join $args "\t"]
    puts $S21_LOG $line
    flush $S21_LOG
}
proc s21_check_error {context} {
    set f [s21_rd 0x002]
    set fc [s21_rd 0x118]
    set aut [s21_rd 0x141]
    if {($f & 0x10) || ($fc & 0x4) || ($aut & 0x4)} {
        error "$context: RTL ERROR forward=$f FC=$fc TRAIN=$aut"
    }
}
proc s21_init {} {
    global S21_MODE
    set conv [s21_vec kernel_weights.mem 36]
    set fc [s21_vec classifier_weights.mem 6760]
    set bias [s21_vec classifier_biases.mem 10]
    for {set k 0} {$k < 4} {incr k} {
        s21_wr 0x010 $k
        s21_wr 0x011 1
        for {set t 0} {$t < 9} {incr t} {
            s21_wr 0x012 [expr {($t << 8) | [lindex $conv [expr {$k*9+$t}]]}]
        }
        s21_wr 0x013 1
    }
    for {set i 0} {$i < 6760} {incr i} {
        s21_wr 0x110 $i
        s21_wr 0x111 [lindex $fc $i]
        if {$i > 0 && $i % 1000 == 0} {puts "S21 INIT FC: $i / 6760"}
    }
    for {set c 0} {$c < 10} {incr c} {
        s21_wr 0x112 $c
        s21_wr 0x113 [lindex $bias $c]
    }
    set status [s21_rd 0x002]
    if {($status & 0x8) == 0} {error "Convolution weights not ready: $status"}
    set ena [expr {$S21_MODE eq "joint" ? 1 : 0}]
    s21_wr 0x148 $ena
    s21_assert "CONV_UPDATE_ENABLE" [s21_rd 0x148] $ena
    s21_check_error INIT
    puts "S21 INIT: 6806 parameters; mode=$S21_MODE; conv_update_enable=$ena"
    s21_record INIT $S21_MODE 6806 $ena
}
proc s21_stage_image {stem} {
    set words [s21_vec "${stem}_image.mem" 196]
    for {set i 0} {$i < 196} {incr i} {
        s21_wr [expr {0x040+$i}] [lindex $words $i]
    }
    set status [s21_rd 0x002]
    if {($status & 0x0C) != 0x0C || ($status & 0x11) != 0} {
        error "Image staging $stem failed. FORWARD_STATUS=$status"
    }
}
proc s21_poll_eval {} {
    for {set i 0} {$i < 15000} {incr i} {
        set f [s21_rd 0x002]
        set fc [s21_rd 0x118]
        if {($f & 0x10) || ($fc & 0x4)} {error "EVAL status error: forward=$f fc=$fc"}
        if {($f & 2) && !($f & 1) && ($fc & 2) && !($fc & 1)} {return}
    }
    error "EVAL timeout"
}
proc s21_eval_epoch {epoch} {
    global S21_MODE_PREFIX
    set correct 0
    set fw_total 0
    set fc_total 0
    set fw_min 0x7FFFFFFF
    set fw_max 0
    set fc_min 0x7FFFFFFF
    set fc_max 0
    for {set i 0} {$i < 1000} {incr i} {
        s21_stage_image "s16_val$i"
        set eval_t0 [clock milliseconds]
        s21_wr 0x001 1
        s21_poll_eval
        set eval_host_ms [expr {[clock milliseconds] - $eval_t0}]
        set forward_cycles [s21_rd 0x003]
        set fc_cycles [s21_rd 0x11A]
        if {$forward_cycles <= 0 || $forward_cycles > 100000 || $fc_cycles <= 0 || $fc_cycles > 100000} {
            error "Unexpected EVAL engine cycle counters ep=$epoch image=$i forward=$forward_cycles fc=$fc_cycles"
        }
        incr fw_total $forward_cycles
        incr fc_total $fc_cycles
        if {$forward_cycles < $fw_min} {set fw_min $forward_cycles}
        if {$forward_cycles > $fw_max} {set fw_max $forward_cycles}
        if {$fc_cycles < $fc_min} {set fc_min $fc_cycles}
        if {$fc_cycles > $fc_max} {set fc_max $fc_cycles}
        set observed [s21_rd 0x117]
        set expected [lindex [s21_vec [format "%s_epoch%d_val%d_digit.mem" $S21_MODE_PREFIX $epoch $i] 1] 0]
        s21_assert "EVAL epoch=$epoch index=$i predicted" $observed $expected
        set scores [s21_vec [format "%s_epoch%d_val%d_scores.mem" $S21_MODE_PREFIX $epoch $i] 10]
        for {set c 0} {$c < 10} {incr c} {
            s21_wr 0x114 $c
            set low [s21_rd 0x115]
            set high [s21_rd 0x116]
            set score [expr {(($high & 0xFFFF) << 32) | $low}]
            s21_assert "EVAL epoch=$epoch index=$i score_class=$c" $score [lindex $scores $c]
        }
        set label [lindex [s21_vec "s16_val${i}_label.mem" 1] 0]
        set ok [expr {$observed == $label ? 1 : 0}]
        incr correct $ok
        s21_record EVAL $epoch $i $label $observed $ok
        s21_record EVAL_LATENCY $epoch $i $forward_cycles $fc_cycles $eval_host_ms
        puts "S21 EVAL epoch=$epoch image=$i label=$label predicted=$observed scores=GOLDEN_PASS forward_cycles=$forward_cycles fc_cycles=$fc_cycles"
    }
    global S21_MODE
    set acc [s21_gold "${S21_MODE}_expected_accuracy.mem" 5]
    s21_assert "EPOCH $epoch validation accuracy" $correct [lindex $acc $epoch]
    puts "S21 VALIDATION epoch=$epoch accuracy=$correct/1000 GOLDEN PASS"
    s21_record ACCURACY $epoch $correct 1000
    s21_record INFERENCE_SUMMARY $epoch $fw_total $fc_total $fw_min $fw_max $fc_min $fc_max
    puts "S21 INFERENCE epoch=$epoch forward_avg_cycles=[format %.2f [expr {$fw_total/1000.0}]] FC_avg_cycles=[format %.2f [expr {$fc_total/1000.0}]] (separate engine counters; not end-to-end latency)"
    return $correct
}
proc s21_train_step {step} {
    global S21_MODE_PREFIX
    set idx [lindex [s21_vec [format "%s_step%d_image_index.mem" $S21_MODE_PREFIX $step] 1] 0]
    set lbl [lindex [s21_vec "s16_train${idx}_label.mem" 1] 0]
    set pred [lindex [s21_vec [format "%s_step%d_prediction.mem" $S21_MODE_PREFIX $step] 1] 0]
    set update [lindex [s21_vec [format "%s_step%d_update.mem" $S21_MODE_PREFIX $step] 1] 0]
    set prior_cnt [s21_rd 0x144]
    set prior_updates [s21_rd 0x145]
    s21_stage_image "s16_train$idx"
    s21_wr 0x120 $lbl
    set begin [clock milliseconds]
    s21_wr 0x140 1
    set valid 0
    for {set poll 0} {$poll < 50000} {incr poll} {
        set status [s21_rd 0x141]
        if {$status & 4} {error "TRAIN step=$step failed, status=$status fsm=[s21_rd 0x147]"}
        set cnt [s21_rd 0x144]
        if {($status & 2) && !($status & 1) && $cnt == ($prior_cnt+1)} {
            set valid 1
            break
        }
    }
    if {!$valid} {error "TRAIN step=$step timeout or sample counter failed"}
    set wall_ms [expr {[clock milliseconds] - $begin}]
    set cycles [s21_rd 0x142]
    set observed_update [expr {($status >> 3) & 1}]
    s21_assert "TRAIN step=$step update flag" $observed_update $update
    s21_assert "TRAIN step=$step update counter" [s21_rd 0x145] [expr {$prior_updates+$update}]
    s21_assert "TRAIN step=$step label/pred" [s21_rd 0x146] [expr {($lbl<<4)|$pred}]
    if {$cycles <= 0 || $cycles > 500000} {error "TRAIN step=$step invalid cycles=$cycles"}
    s21_check_error "TRAIN step=$step"
    puts "S21 TRAIN step=$step index=$idx label=$lbl predicted=$pred update=$update cycles=$cycles GOLDEN PASS"
    s21_record TRAIN $step $idx $lbl $pred $update $cycles $wall_ms
    return [list $cycles $update $wall_ms]
}
proc s21_checkpoint {step full_fc} {
    global S21_MODE S21_MODE_PREFIX
    set prefix "${S21_MODE_PREFIX}_checkpoint${step}"
    set fc [s21_vec "${prefix}_fc.mem" 6760]
    set bias [s21_vec "${prefix}_bias.mem" 10]
    set conv [s21_vec "${prefix}_conv.mem" 36]
    if {$full_fc} {
        set indices {}
        for {set i 0} {$i < 6760} {incr i} {lappend indices $i}
    } else {
        set count [lindex [s21_gold "${S21_MODE}_checkpoint${step}_fc_count.mem" 1] 0]
        set indices [s21_gold "${S21_MODE}_checkpoint${step}_fc_indices.mem" $count]
    }
    foreach i $indices {
        s21_wr 0x110 $i
        set actual [s21_s32 [s21_rd 0x137]]
        s21_assert "CHECKPOINT step=$step FC_index=$i" $actual [s21_s8 [lindex $fc $i]]
    }
    for {set i 0} {$i < 10} {incr i} {
        s21_wr 0x112 $i
        s21_assert "CHECKPOINT step=$step bias_index=$i" [s21_rd 0x138] [s21_u32 [lindex $bias $i]]
    }
    for {set i 0} {$i < 36} {incr i} {
        s21_wr 0x13A $i
        s21_assert "CHECKPOINT step=$step conv_index=$i" [s21_s32 [s21_rd 0x139]] [s21_s8 [lindex $conv $i]]
    }
    puts "S21 CHECKPOINT step=$step FC=[llength $indices]/6760 BIAS=10/10 CONV=36/36 GOLDEN PASS"
    s21_record CHECKPOINT $step [llength $indices] 10 36
}

proc s21_checkpoint_initial {} {
    set fc [s21_vec classifier_weights.mem 6760]
    set bias [s21_vec classifier_biases.mem 10]
    set conv [s21_vec kernel_weights.mem 36]
    global S21_MODE
    set count [lindex [s21_gold "${S21_MODE}_initial_fc_count.mem" 1] 0]
    set indices [s21_gold "${S21_MODE}_initial_fc_indices.mem" $count]
    foreach i $indices {
        s21_wr 0x110 $i
        s21_assert "INIT FC index=$i" [s21_s32 [s21_rd 0x137]] [s21_s8 [lindex $fc $i]]
    }
    for {set i 0} {$i < 10} {incr i} {
        s21_wr 0x112 $i
        s21_assert "INIT bias index=$i" [s21_rd 0x138] [s21_u32 [lindex $bias $i]]
    }
    for {set i 0} {$i < 36} {incr i} {
        s21_wr 0x13A $i
        s21_assert "INIT conv index=$i" [s21_s32 [s21_rd 0x139]] [s21_s8 [lindex $conv $i]]
    }
    puts "S21 INITIAL BANKS FC=$count/6760 BIAS=10/10 CONV=36/36 GOLDEN PASS"
    s21_record INITIAL_READBACK $count 10 36
}

# Runtime safety: expect explicitly generated real-MNIST Stage21 Golden files.
if {![file exists [file join $S21_G hardware_guard.txt]]} {
    error "Stage21 Golden files missing. From Stage17 root run: python python/stage21_prepare.py --seed $S21_SEED"
}
set guard [open [file join $S21_G hardware_guard.txt] r]
set note [read $guard]
close $guard
if {[string first "real_Keras_MNIST" $note] < 0 || [string first "train=200" $note] < 0 || [string first "validation=1000" $note] < 0 || [string first "epochs=3" $note] < 0 || [string first "shuffle=$S21_SHUFFLE_SEED" $note] < 0 || [string first "partition=x_test" $note] < 0} {
    error "Refusing FPGA training: Stage21 Golden not marked as real Keras MNIST x_train/x_test 200/1000/3 shuffled"
}
set config [s21_gold stage21_config.mem 7]
if {[join $config ,] ne "200,1000,3,25,6760,10,36"} {error "Incorrect Stage21 config: $config"}
set s21_paths [get_service_paths master]
if {$S21_MASTER_INDEX < 0 || [llength $s21_paths] <= $S21_MASTER_INDEX} {
    error "No usable JTAG Avalon master at index $S21_MASTER_INDEX; found $s21_paths"
}
file mkdir $S21_RESULT_DIR
set S21_LOG_PATH [file join $S21_RESULT_DIR "${S21_MODE}_hardware_results.tsv"]
# Do not overwrite a previously completed experiment without an explicit opt-in.
if {[file exists $S21_LOG_PATH]} {
    set prior [open $S21_LOG_PATH r]
    set prior_text [read $prior]
    close $prior
    if {[string first "STATUS\tPASS" $prior_text] >= 0 && (![info exists S21_OVERWRITE_RESULT] || !$S21_OVERWRITE_RESULT)} {
        error "Existing Stage21 PASS log at $S21_LOG_PATH. Set S21_OVERWRITE_RESULT 1 to replace it."
    }
    file copy -force $S21_LOG_PATH "${S21_LOG_PATH}.previous_[clock seconds]"
}
set S21_LOG [open $S21_LOG_PATH w]
fconfigure $S21_LOG -buffering line
s21_record FORMAT stage21_generalization_v1
s21_record MODE $S21_MODE
s21_record SEED $S21_SEED $S21_SHUFFLE_SEED
s21_record STATUS STARTED
set S21_MP [claim_service master [lindex $s21_paths $S21_MASTER_INDEX] cnn_v11_stage21]
set S21_FAILURE [catch {
    s21_assert "MN17 wrapper ID" [s21_rd 0x14F] 0x4D4E3137
    s21_assert "MN16 auto-train ID" [s21_rd 0x143] 0x4D4E3136
    s21_assert "MN11 forward ID" [s21_rd 0x000] 0x4D4E3131
    puts "S21 SOF ID VERIFIED; Stage17 bitstream reused"
    s21_init
    # First check initialized parameters on FPGA before any training.
    # Epoch0 weights are identical to the initial banks.
    s21_checkpoint_initial
    set t0 [clock milliseconds]
    set before [s21_eval_epoch 0]
    set train_cycles 0
    set train_ms 0
    set train_updates 0
    for {set epoch 1} {$epoch <= 3} {incr epoch} {
        set epoch_cycles 0
        set epoch_updates 0
        set epoch_host_ms 0
        for {set k 0} {$k < 200} {incr k} {
            set step [expr {($epoch-1)*200+$k}]
            set result [s21_train_step $step]
            incr train_cycles [lindex $result 0]
            incr train_updates [lindex $result 1]
            incr train_ms [lindex $result 2]
            incr epoch_cycles [lindex $result 0]
            incr epoch_updates [lindex $result 1]
            incr epoch_host_ms [lindex $result 2]
            if {$S21_CHECKPOINT_READBACK && ($step+1)%25 == 0} {
                s21_checkpoint $step 0
            }
        }
        if {$S21_FULL_EPOCH_READBACK} {s21_checkpoint [expr {$epoch*200-1}] 1}
        set after [s21_eval_epoch $epoch]
        set stats [s21_gold "${S21_MODE}_expected_accuracy.mem" 5]
        s21_assert "Epoch=$epoch expected accuracy" $after [lindex $stats $epoch]
        s21_record EPOCH_SUMMARY $epoch $after $epoch_updates $epoch_cycles $epoch_host_ms
        puts "S21 EPOCH RESULT epoch=$epoch accuracy=$after/1000 updates=$epoch_updates cycles=$epoch_cycles GOLDEN PASS"
    }
    set stats [s21_gold "${S21_MODE}_expected_accuracy.mem" 5]
    s21_assert "Training updates" $train_updates [lindex $stats 4]
    s21_check_error COMPLETE
    set total_ms [expr {[clock milliseconds]-$t0}]
    puts "S21 SUMMARY mode=$S21_MODE seed=$S21_SEED validation=$before/1000->$after/1000 updates=$train_updates/600 total_train_cycles=$train_cycles"
    puts "S21 TIMING engine_cycles=$train_cycles engine_ms_at_50MHz=[format %.3f [expr {$train_cycles/50000.0}]] host_train_ms=$train_ms total_host_ms=$total_ms"
    s21_record SUMMARY $before $after $train_updates $train_cycles $train_ms $total_ms
    s21_record FULL_EPOCH_READBACK $S21_FULL_EPOCH_READBACK
    s21_record STATUS PASS
    puts "CNN V11 STAGE21 PHYSICAL FPGA 200-TRAIN/1000-TEST/3-EPOCH ${S21_MODE} GOLDEN: ALL CHECKS PASSED"
} S21_ERROR S21_OPTS]
if {$S21_FAILURE} {
    puts "S21 FAILED: $S21_ERROR"
    s21_record STATUS FAIL
    s21_record ERROR $S21_ERROR
}
catch {release_service master $S21_MP}
catch {close $S21_LOG}
puts "Stage21 result log: $S21_LOG_PATH"
if {$S21_FAILURE} {return -options $S21_OPTS $S21_ERROR}

