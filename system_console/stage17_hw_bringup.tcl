# Stage17 System Console Tcl: 1 real MNIST TRAIN on FPGA + 2 real EVAL before/after.
# Absolute require: user creates Qsys SOF, programs board, generates vectors locally.
# Source with: set S17_ALLOW_REINITIALIZE 1; set S17_MODE frozen; source system_console/stage17_hw_bringup.tcl
# To test both modes independently, reprogram SOF or press KEY[0] to reset between runs.

if {![info exists S17_ALLOW_REINITIALIZE] || $S17_ALLOW_REINITIALIZE != 1} {
    error "Set S17_ALLOW_REINITIALIZE=1 to overwrite on-board CNN weights (explicit opt-in required)"
}
if {![info exists S17_MODE]} {set S17_MODE frozen}
if {$S17_MODE ne "frozen" && $S17_MODE ne "joint"} {error "S17_MODE must be frozen or joint"}
if {![info exists S17_BASE]} {set S17_BASE 0x1000}
if {![info exists S17_FULL_FC_READBACK]} {set S17_FULL_FC_READBACK 0}
if {![info exists S17_MASTER_INDEX]} {set S17_MASTER_INDEX 0}
set S17_ROOT [file dirname [file dirname [file normalize [info script]]]]
set S17_V [file join $S17_ROOT vectors]
set S17_M [file join $S17_V stage17]
if {![file exists [file join $S17_M stage17_metadata.json]]} {
    error "Missing Stage17 golden data. First run Stage16 generator with --smoke --download-mnist; then generate_stage17_hw_smoke.py"
}
set f [open [file join $S17_M stage17_metadata.json] r]
set metadata [read $f]
close $f
if {[string first {"source": "real_Keras_MNIST"} $metadata] < 0} {
    error "REFUSING FPGA accuracy claims: Stage17 oracle does not come from real Keras MNIST"
}
proc s17_loadhex {path expected} {
    if {![file exists $path]} {error "Missing vector: $path"}
    set f [open $path r]
    set raw [read $f]
    close $f
    set ans {}
    foreach line [split [string trim $raw] "\n"] {
        set line [string trim $line]
        if {$line eq ""} {continue}
        if {![regexp {^[0-9a-fA-F]+$} $line]} {error "Bad hex entry in $path: $line"}
        lappend ans [expr 0x$line]
    }
    if {[llength $ans] != $expected} {error "$path expected $expected entries, got [llength $ans]"}
    return $ans
}
proc s17_val {rel expected} {
    global S17_V
    return [s17_loadhex [file join $S17_V $rel] $expected]
}
proc s17_gold {rel expected} {
    global S17_M
    return [s17_loadhex [file join $S17_M $rel] $expected]
}
proc s17_u32 {x} {return [expr {wide($x) & 0xFFFFFFFF}]}
proc s17_s32 {x} {
    set u [s17_u32 $x]
    return [expr {$u>=0x80000000 ? $u-0x100000000 : $u}]
}
proc s17_wr {word value} {
    global S17_MP S17_BASE
    if {$word < 0 || $word > 0x1FF} {error "WORD address out of range"}
    master_write_32 $S17_MP [expr {$S17_BASE+4*$word}] [s17_u32 $value]
}
proc s17_rd {word} {
    global S17_MP S17_BASE
    if {$word < 0 || $word > 0x1FF} {error "WORD address out of range"}
    return [s17_u32 [lindex [master_read_32 $S17_MP [expr {$S17_BASE+4*$word}] 1] 0]]
}
proc s17_assert_eq {context actual expected} {
    if {$actual != $expected} {
        error "$context expected=[format 0x%X $expected], observed=[format 0x%X $actual]"
    }
}
proc s17_check_core_errors {phase} {
    set s [s17_rd 0x002]
    set fc [s17_rd 0x118]
    set auto [s17_rd 0x141]
    if {($s & 0x10) || ($fc & 4) || ($auto & 4)} {
        error "$phase: CORE ERROR: FORWARD=$s FC=$fc TRAIN=$auto"
    }
}
proc s17_init_banks {} {
    global S17_MODE
    set kw [s17_val kernel_weights.mem 36]
    set fw [s17_val classifier_weights.mem 6760]
    set bb [s17_val classifier_biases.mem 10]
    for {set k 0} {$k < 4} {incr k} {
        s17_wr 0x010 $k
        s17_wr 0x011 1
        for {set tap 0} {$tap < 9} {incr tap} {
            s17_wr 0x012 [expr {($tap << 8) | [lindex $kw [expr {$k*9+$tap}]]}]
        }
        s17_wr 0x013 1
    }
    for {set i 0} {$i < 6760} {incr i} {
        s17_wr 0x110 $i
        s17_wr 0x111 [lindex $fw $i]
        if {$i > 0 && ($i % 1000)==0} {puts "[format {ST17 INIT: %d/6760 FC weights} $i]"}
    }
    for {set c 0} {$c < 10} {incr c} {
        s17_wr 0x112 $c
        s17_wr 0x113 [lindex $bb $c]
    }
    set s [s17_rd 0x002]
    if {($s & 0x8)==0} {error "Four convolution kernels not ready (STATUS=$s)"}
    s17_check_core_errors INITIALIZE
    set modecode [expr {$S17_MODE eq "joint" ? 1 : 0}]
    s17_wr 0x148 $modecode
    s17_assert_eq "CONV_UPDATE_ENABLE" [s17_rd 0x148] $modecode
    puts "[format {ST17 INIT: 6806 parameters, mode=%s, ConvUpdateEnable=%d} $S17_MODE $modecode]"
}
proc s17_stage_image {rel} {
    set words [s17_val $rel 196]
    for {set i 0} {$i < 196} {incr i} {
        s17_wr [expr {0x040+$i}] [lindex $words $i]
    }
    set s [s17_rd 0x002]
    if {($s & 0x0C)!=0x0C || ($s & 0x11)!=0} {
        error "Staging failed $rel: FORWARD_STATUS=$s"
    }
}
proc s17_poll_eval {} {
    for {set poll 0} {$poll < 10000} {incr poll} {
        set stage [s17_rd 0x002]
        set fc [s17_rd 0x118]
        if {($stage & 0x10) || ($fc & 4)} {error "EVAL error status forward=$stage fc=$fc"}
        if {($stage & 0x2) && !($stage & 0x1) && ($fc & 0x2) && !($fc & 0x1)} {
            return
        }
    }
    error "EVAL timeout: no ready FC result"
}
proc s17_eval {epoch i} {
    global S17_MODE
    s17_stage_image [format "s16_val%d_image.mem" $i]
    s17_wr 0x001 1
    s17_poll_eval
    set pred [s17_rd 0x117]
    set exp [lindex [s17_gold [format "%s_%s_val%d_pred.mem" $S17_MODE $epoch $i] 1] 0]
    s17_assert_eq "EVAL $epoch sample=$i digit" $pred $exp
    set expected [s17_gold [format "%s_%s_val%d_scores.mem" $S17_MODE $epoch $i] 10]
    for {set c 0} {$c < 10} {incr c} {
        s17_wr 0x114 $c
        set lo [s17_rd 0x115]
        set hi [s17_rd 0x116]
        set score [expr {(($hi & 0xFFFF) << 32) | $lo}]
        s17_assert_eq "EVAL $epoch sample=$i score class=$c" $score [lindex $expected $c]
    }
    puts "[format {ST17 EVAL GOLDEN PASS: mode=%s %s sample=%d predicted=%d} $S17_MODE $epoch $i $pred]"
}
proc s17_train_one {} {
    global S17_MODE
    s17_stage_image s16_train0_image.mem
    set label [lindex [s17_val s16_train0_label.mem 1] 0]
    set oldcnt [s17_rd 0x144]
    set oldupd [s17_rd 0x145]
    s17_wr 0x120 $label
    s17_wr 0x140 1
    set s 0
    for {set poll 0} {$poll < 20000} {incr poll} {
        set s [s17_rd 0x141]
        if {$s & 4} {error "TRAIN error: AUTO_STATUS=$s state=[s17_rd 0x147]"}
        set cnt [s17_rd 0x144]
        if {($s & 0x2) && !($s & 0x1) && $cnt == ($oldcnt+1)} {break}
    }
    if {!(($s & 2) && !($s & 1))} {error "TRAIN timed out"}
    set expected_pred [lindex [s17_gold [format "%s_train0_pred.mem" $S17_MODE] 1] 0]
    set expected_update [lindex [s17_gold [format "%s_train0_update.mem" $S17_MODE] 1] 0]
    s17_assert_eq "TRAIN updated flag" [expr {($s>>3)&1}] $expected_update
    s17_assert_eq "TRAIN update count" [s17_rd 0x145] [expr {$oldupd+$expected_update}]
    s17_assert_eq "TRAIN label/pred" [s17_rd 0x146] [expr {($label<<4)|$expected_pred}]
    puts "[format {ST17 TRAIN GOLDEN PASS: label=%d predicted_before=%d updated=%d cycles=%d} $label $expected_pred $expected_update [s17_rd 0x142]]"
}
proc s17_readback {after} {
    global S17_MODE S17_FULL_FC_READBACK
    if {$after} {
        set modeprefix [format "%s_after1_" $S17_MODE]
        set fc [s17_gold "${modeprefix}fc.mem" 6760]
        set bias [s17_gold "${modeprefix}bias.mem" 10]
        set conv [s17_gold "${modeprefix}conv.mem" 36]
    } else {
        set fc [s17_val classifier_weights.mem 6760]
        set bias [s17_val classifier_biases.mem 10]
        set conv [s17_val kernel_weights.mem 36]
    }
    set ix [s17_gold fc_sample_indices.mem [lindex [s17_gold fc_sample_count.mem 1] 0]]
    if {$S17_FULL_FC_READBACK} {
        set ix {}
        for {set i 0} {$i < 6760} {incr i} {lappend ix $i}
    }
    foreach i $ix {
        s17_wr 0x110 $i
        set observed [s17_s32 [s17_rd 0x137]]
        set expect [lindex $fc $i]
        if {$expect>=128} {set expect [expr {$expect-256}]}
        s17_assert_eq "FC readback index=$i" $observed $expect
    }
    for {set i 0} {$i < 10} {incr i} {
        s17_wr 0x112 $i
        set observed [s17_rd 0x138]
        s17_assert_eq "Bias readback index=$i" $observed [expr {[lindex $bias $i]&0xFFFFFFFF}]
    }
    for {set i 0} {$i < 36} {incr i} {
        s17_wr 0x13A $i
        set observed [s17_s32 [s17_rd 0x139]]
        set expect [lindex $conv $i]
        if {$expect>=128} {set expect [expr {$expect-256}]}
        s17_assert_eq "Conv readback index=$i" $observed $expect
    }
    puts "[format {ST17 READBACK GOLDEN PASS: after_train=%d FC_checked=%d/6760 bias=10/10 conv=36/36} $after [llength $ix]]"
}
set masters [get_service_paths master]
if {[llength $masters] <= $S17_MASTER_INDEX || $S17_MASTER_INDEX < 0} {
    error "JTAG master not found: index=$S17_MASTER_INDEX, services=$masters"
}
set S17_MP [claim_service master [lindex $masters $S17_MASTER_INDEX] cnn_v11_stage17]
set S17_FAILURE [catch {
    s17_assert_eq "Hardware MN17 wrapper ID" [s17_rd 0x14F] 0x4D4E3137
    s17_assert_eq "Original V11 autonomous-train ID" [s17_rd 0x143] 0x4D4E3136
    s17_assert_eq "V11 forward ID" [s17_rd 0x000] 0x4D4E3131
    puts "ST17 SOF ID VERIFIED: MN17 wrapper + MN16 RTL + MN11 forward"
    s17_init_banks
    s17_readback 0
    for {set i 0} {$i < 2} {incr i} {s17_eval before $i}
    s17_train_one
    s17_readback 1
    for {set i 0} {$i < 2} {incr i} {s17_eval after $i}
    s17_check_core_errors COMPLETE
    puts "CNN V11 STAGE17 PHYSICAL FPGA 1-TRAIN/2-VAL GOLDEN: ALL CHECKS PASSED"
} S17_ERROR S17_OPTS]
catch {release_service master $S17_MP}
if {$S17_FAILURE} {return -options $S17_OPTS $S17_ERROR}
