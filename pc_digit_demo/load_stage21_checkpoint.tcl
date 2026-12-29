# V12: load a complete Stage21 *trained* checkpoint over JTAG, verify all 6,806 values.
# Uses the existing V12 Avalon-MM register map and the proven Stage21 hardware flow.
# Does not run a training step, recompile, or reset the FPGA.
# Default source: Stage17/stage21_oracle/seed0/vectors/s16_joint_epoch3_weights_{fc,bias,conv}.mem
# Set V12_CKPT_SEED and V12_CKPT_EPOCH before 'source' to select an alternate checkpoint.
# Usage from V12 root: source pc_digit_demo/load_stage21_checkpoint.tcl

if {![info exists V12_CKPT_SEED]} {set V12_CKPT_SEED 0}
if {![info exists V12_CKPT_EPOCH]} {set V12_CKPT_EPOCH 3}
if {![info exists V12_CKPT_BASE]} {set V12_CKPT_BASE 0x1000}
if {![info exists V12_CKPT_MASTER_INDEX]} {set V12_CKPT_MASTER_INDEX 0}
if {$V12_CKPT_SEED ni {0 1 2}} {error "V12_CKPT_SEED must be 0, 1 or 2"}
if {$V12_CKPT_EPOCH ni {0 1 2 3}} {error "V12_CKPT_EPOCH must be 0..3"}
set V12_CKPT_PROJECT [file dirname [file dirname [file normalize [info script]]]]
if {![info exists V12_CKPT_STAGE17_ROOT]} {
    set V12_CKPT_STAGE17_ROOT [file join $V12_CKPT_PROJECT weights]
}
set V12_CKPT_VECTOR_DIR [file join $V12_CKPT_STAGE17_ROOT stage21_oracle seed${V12_CKPT_SEED} vectors]
set V12_CKPT_PREFIX s16_joint_epoch${V12_CKPT_EPOCH}_weights

proc v12_ckpt_read_file {suffix expected width} {
    global V12_CKPT_VECTOR_DIR V12_CKPT_PREFIX
    set path [file join $V12_CKPT_VECTOR_DIR "${V12_CKPT_PREFIX}_${suffix}.mem"]
    if {![file isfile $path]} {error "Missing checkpoint component: $path"}
    set f [open $path r]
    set text [read $f]
    close $f
    set values {}
    foreach line [split [string trim $text] "\n"] {
        set hex [string trim $line]
        if {$hex eq ""} {continue}
        if {[string length $hex] != $width || ![regexp {^[0-9A-Fa-f]+$} $hex]} {
            error "Unexpected hex word in $path: $hex (expected $width hex characters)"
        }
        scan $hex %x value; lappend values $value
    }
    if {[llength $values] != $expected} {
        error "Wrong checkpoint size in $path: [llength $values] instead of $expected"
    }
    return $values
}
proc v12_ckpt_wr {address value} {
    global V12_CKPT_MP V12_CKPT_BASE
    master_write_32 $V12_CKPT_MP [expr {$V12_CKPT_BASE + 4*$address}] [expr {wide($value) & 0xFFFFFFFF}]
}
proc v12_ckpt_rd {address} {
    global V12_CKPT_MP V12_CKPT_BASE
    set d [master_read_32 $V12_CKPT_MP [expr {$V12_CKPT_BASE + 4*$address}] 1]
    return [expr {wide([lindex $d 0]) & 0xFFFFFFFF}]
}
proc v12_ckpt_signed8 {n} {
    set n [expr {$n & 255}]
    return [expr {$n >= 128 ? $n - 256 : $n}]
}
proc v12_ckpt_signed32 {n} {
    set n [expr {wide($n) & 0xFFFFFFFF}]
    return [expr {$n >= 0x80000000 ? $n - 0x100000000 : $n}]
}

# Preflight all three matching files before any Avalon write or master claim.
set V12_CKPT_FC   [v12_ckpt_read_file fc   6760 2]
set V12_CKPT_BIAS [v12_ckpt_read_file bias 10   8]
set V12_CKPT_CONV [v12_ckpt_read_file conv 36   2]
puts "CHECKPOINT PREFLIGHT PASS: joint epoch=$V12_CKPT_EPOCH seed=$V12_CKPT_SEED FC=6760 BIAS=10 CONV=36"
puts "Checkpoint directory: $V12_CKPT_VECTOR_DIR"
set V12_CKPT_PATHS [get_service_paths master]
if {$V12_CKPT_MASTER_INDEX < 0 || $V12_CKPT_MASTER_INDEX >= [llength $V12_CKPT_PATHS]} {
    error "No master at index $V12_CKPT_MASTER_INDEX; available: $V12_CKPT_PATHS"
}
set V12_CKPT_MP [claim_service master [lindex $V12_CKPT_PATHS $V12_CKPT_MASTER_INDEX] v12_checkpoint_loader]
set V12_CKPT_FAILED [catch {
    # Verify the firmware family and that no computation is currently running.
    set fc_id [v12_ckpt_rd 0x119]
    if {$fc_id != 0x4D4E3132} {error [format "FC ID 0x%08X is not MN12" $fc_id]}
    set forward_id [v12_ckpt_rd 0x000]
    if {$forward_id != 0x4D4E3131} {error [format "Forward ID 0x%08X is not MN11" $forward_id]}
    set fstatus [v12_ckpt_rd 0x002]
    set fcstatus [v12_ckpt_rd 0x118]
    set tstatus [v12_ckpt_rd 0x141]
    if {($fstatus & 0x01) || ($fcstatus & 0x01) || ($tstatus & 0x01)} {
        error "Core is busy: forward=$fstatus FC=$fcstatus TRAIN=$tstatus"
    }
    puts "FPGA READY FOR CHECKPOINT LOAD: forward=$fstatus FC=$fcstatus TRAIN=$tstatus"

    # Same external Avalon register sequence as the validated Stage21 hardware loader.
    for {set k 0} {$k < 4} {incr k} {
        v12_ckpt_wr 0x010 $k
        v12_ckpt_wr 0x011 1
        for {set tap 0} {$tap < 9} {incr tap} {
            v12_ckpt_wr 0x012 [expr {($tap << 8) | [lindex $V12_CKPT_CONV [expr {$k*9 + $tap}]]}]
        }
        v12_ckpt_wr 0x013 1
    }
    puts "Convolution weights loaded: 36 / 36"

    for {set i 0} {$i < 6760} {incr i} {
        v12_ckpt_wr 0x110 $i
        v12_ckpt_wr 0x111 [lindex $V12_CKPT_FC $i]
        if {$i > 0 && ($i % 1000) == 0} {puts "FC weights loaded: $i / 6760"}
    }
    puts "FC weights loaded: 6760 / 6760"
    for {set c 0} {$c < 10} {incr c} {
        v12_ckpt_wr 0x112 $c
        v12_ckpt_wr 0x113 [lindex $V12_CKPT_BIAS $c]
    }
    # Frozen mode is sufficient for inference and protects the Conv bank if training is run later.
    v12_ckpt_wr 0x148 0
    set ready [v12_ckpt_rd 0x002]
    if {($ready & 0x08) == 0} {error "Convolution kernel-ready bit is not set: forward=$ready"}

    # Full, not sampled, readback of ALL trained parameters.
    for {set i 0} {$i < 6760} {incr i} {
        v12_ckpt_wr 0x110 $i
        set got [v12_ckpt_signed32 [v12_ckpt_rd 0x137]]
        set want [v12_ckpt_signed8 [lindex $V12_CKPT_FC $i]]
        if {$got != $want} {error "FC READBACK MISMATCH at index=$i actual=$got expected=$want"}
        if {$i > 0 && ($i % 1000) == 0} {puts "FC readback verified: $i / 6760"}
    }
    for {set c 0} {$c < 10} {incr c} {
        v12_ckpt_wr 0x112 $c
        set got [v12_ckpt_rd 0x138]
        set want [expr {wide([lindex $V12_CKPT_BIAS $c]) & 0xFFFFFFFF}]
        if {$got != $want} {error "BIAS READBACK MISMATCH at index=$c actual=$got expected=$want"}
    }
    for {set i 0} {$i < 36} {incr i} {
        v12_ckpt_wr 0x13A $i
        set got [v12_ckpt_signed32 [v12_ckpt_rd 0x139]]
        set want [v12_ckpt_signed8 [lindex $V12_CKPT_CONV $i]]
        if {$got != $want} {error "CONV READBACK MISMATCH at index=$i actual=$got expected=$want"}
    }
    set fstatus [v12_ckpt_rd 0x002]
    set fcstatus [v12_ckpt_rd 0x118]
    if {($fstatus & 0x10) || ($fcstatus & 0x04)} {
        error "FPGA sticky error after loading: forward=$fstatus FC=$fcstatus"
    }
    puts "V12 CHECKPOINT LOAD + FULL READBACK: ALL 6806 PARAMETERS MATCH (seed=$V12_CKPT_SEED epoch=$V12_CKPT_EPOCH)"
    puts "V12 TRAINED WEIGHTS READY FOR HANDWRITTEN DIGIT INFERENCE"
} V12_CKPT_ERR V12_CKPT_OPTS]
catch {close_service master $V12_CKPT_MP}
if {$V12_CKPT_FAILED} {return -options $V12_CKPT_OPTS $V12_CKPT_ERR}
