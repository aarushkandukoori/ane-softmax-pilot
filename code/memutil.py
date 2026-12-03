"""Small helpers: this process's memory as macOS counts it, and system-wide page counts.

proc_pid_rusage(pid, RUSAGE_INFO_V4) gives ri_phys_footprint, the number Activity Monitor calls "Memory" and
the kernel uses for memory limits; ri_lifetime_max_phys_footprint is its peak since the process started.
"""
import ctypes
import ctypes.util
import os
import re
import subprocess

_libc = ctypes.CDLL(ctypes.util.find_library("c"))
U64 = ctypes.c_uint64


class RUsageInfoV4(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(n, U64) for n in [
        "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins",
        "ri_wired_size", "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime",
        "ri_proc_exit_abstime", "ri_child_user_time", "ri_child_system_time", "ri_child_pkg_idle_wkups",
        "ri_child_interrupt_wkups", "ri_child_pageins", "ri_child_elapsed_abstime", "ri_diskio_bytesread",
        "ri_diskio_byteswritten",
        # v3
        "ri_cpu_time_qos_default", "ri_cpu_time_qos_maintenance", "ri_cpu_time_qos_background",
        "ri_cpu_time_qos_utility", "ri_cpu_time_qos_legacy", "ri_cpu_time_qos_user_initiated",
        "ri_cpu_time_qos_user_interactive", "ri_billed_system_time", "ri_serviced_system_time",
        # v4
        "ri_logical_writes", "ri_lifetime_max_phys_footprint", "ri_instructions", "ri_cycles",
        "ri_billed_energy", "ri_serviced_energy", "ri_interval_max_phys_footprint", "ri_runnable_time"]]


def rusage(pid=None):
    """Memory counters (MB) for a process (default: this one)."""
    ri = RUsageInfoV4()
    rc = _libc.proc_pid_rusage(pid or os.getpid(), 4, ctypes.byref(ri))
    if rc != 0:
        raise OSError(f"proc_pid_rusage failed rc={rc}")
    mb = 1024 * 1024
    return {
        "phys_footprint_mb": ri.ri_phys_footprint / mb,
        "lifetime_max_phys_footprint_mb": ri.ri_lifetime_max_phys_footprint / mb,
        "resident_mb": ri.ri_resident_size / mb,
        "wired_mb": ri.ri_wired_size / mb,
    }


def vm_stat():
    """System-wide page counts from /usr/bin/vm_stat, in MB."""
    out = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+) bytes", out).group(1))
    vals = {}
    for line in out.splitlines()[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            v = v.strip().rstrip(".")
            if v.isdigit():
                vals[k.strip()] = int(v) * page / (1024 * 1024)
    return {
        "free_mb": vals.get("Pages free", 0),
        "active_mb": vals.get("Pages active", 0),
        "inactive_mb": vals.get("Pages inactive", 0),
        "wired_mb": vals.get("Pages wired down", 0),
        "compressor_mb": vals.get("Pages occupied by compressor", 0),
        "speculative_mb": vals.get("Pages speculative", 0),
    }
