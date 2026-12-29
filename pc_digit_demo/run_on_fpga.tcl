# CNN V12 PC digit demo (JTAG -> existing Avalon-MM slave).
# Run in Quartus System Console after programming a verified V12 SOF and
# initializing all trained CNN weights. DOES NOT initialize/change weights.
# Usage (from V12 project root): source pc_digit_demo/run_on_fpga.tcl
# Optional: set V12_BASE 0x1000; set V12_MASTER_INDEX 0
# NOTE: FC ID MN12 is reused by earlier versions; it does NOT uniquely prove
# the V12 bitstream has been programmed.

if {![info exists V12_BASE]} {set V12_BASE 0x1000}
if {![info exists V12_MASTER_INDEX]} {set V12_MASTER_INDEX 0}
set V12_DEMO_DIR [file dirname [file normalize [info script]]]
set V12_IMAGE [file join $V12_DEMO_DIR output digit_28x28_int8.mem]
if {![file exists $V12_IMAGE]} {
    error "Missing $V12_IMAGE. Run draw_digit.py and click Export first."
}

set fp [open $V12_IMAGE r]
set raw [read $fp]
close $fp
set words {}
foreach line [split [string trim $raw] "\n"] {
    set line [string trim $line]
    if {$line eq ""} {continue}
    if {![regexp {^[0-9a-fA-F]{8}$} $line]} {error "Invalid 32-bit word in image: $line"}
    scan $line %x word
    lappend words $word
}
if {[llength $words] != 196} {error "Image requires 196 words, found [llength $words]"}

set paths [get_service_paths master]
if {[llength $paths] <= $V12_MASTER_INDEX} {error "Master index $V12_MASTER_INDEX not found: $paths"}
set mp [claim_service master [lindex $paths $V12_MASTER_INDEX] v12_digit_demo]
proc v12_read {mp base address} {
    set d [master_read_32 $mp [expr {$base + 4*$address}] 1]
    return [expr {wide([lindex $d 0]) & 0xFFFFFFFF}]
}
proc v12_write {mp base address value} {
    master_write_32 $mp [expr {$base + 4*$address}] [expr {wide($value) & 0xFFFFFFFF}]
}
set result [catch {
    set fc_id [v12_read $mp $V12_BASE 0x119]
    if {$fc_id != 0x4D4E3132} {
        error [format "Unexpected FC IP ID: 0x%08X (expected MN12 family). Check V12_BASE and SOF." $fc_id]
    }
    set stat [v12_read $mp $V12_BASE 0x002]
    if {($stat & 0x08) == 0} {
        error "Conv kernels are not loaded. Initialize the model weights before inference (FORWARD_STATUS=$stat)."
    }
    set fc [v12_read $mp $V12_BASE 0x118]
    if {($stat & 0x11) || ($fc & 0x05)} {
        error "Core busy/error before image staging (FORWARD_STATUS=$stat FC_STATUS=$fc)"
    }

    for {set i 0} {$i < 196} {incr i} {
        v12_write $mp $V12_BASE [expr {0x040+$i}] [lindex $words $i]
    }
    set stat [v12_read $mp $V12_BASE 0x002]
    if {($stat & 0x0C) != 0x0C || ($stat & 0x11)} {
        error "Image staging not ready (FORWARD_STATUS=$stat)"
    }
    v12_write $mp $V12_BASE 0x001 1
    set completed 0
    for {set i 0} {$i < 12000} {incr i} {
        set stat [v12_read $mp $V12_BASE 0x002]
        set fc [v12_read $mp $V12_BASE 0x118]
        if {($stat & 0x10) || ($fc & 4)} {error "FPGA error (FORWARD_STATUS=$stat FC_STATUS=$fc)"}
        if {($stat & 2) && !($stat & 1) && ($fc & 2) && !($fc & 1)} {
            set completed 1
            break
        }
    }
    if {!$completed} {error "Timeout waiting for FPGA CNN inference"}
    set digit [v12_read $mp $V12_BASE 0x117]
    puts "V12 DIGIT PREDICTION: $digit"
    puts "SCORES (signed 48-bit, not calibrated probabilities):"
    for {set c 0} {$c < 10} {incr c} {
        v12_write $mp $V12_BASE 0x114 $c
        set low [v12_read $mp $V12_BASE 0x115]
        set high [v12_read $mp $V12_BASE 0x116]
        set signed48 [expr {(($high & 0xFFFF) << 32) | $low}]
        if {$signed48 & 0x800000000000} {set signed48 [expr {$signed48 - 0x1000000000000}]}
        puts "  class $c = $signed48"
    }
    puts "V12 PC -> JTAG -> FPGA INFERENCE COMPLETE"
} err options]
close_service master $mp
if {$result} {return -options $options $err}
