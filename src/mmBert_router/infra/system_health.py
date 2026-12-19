"""Read-only Linux runtime health probe (/proc & cgroup v2) with clean non-Linux fallback."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any


def _read_cpu_model() -> str | None:
    cpuinfo = Path("/proc/cpuinfo")
    try:
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    parts = line.split(":", 1)
                    if len(parts) == 2 and parts[1].strip():
                        return parts[1].strip()
    except OSError:
        pass
    proc = platform.processor()
    return proc.strip() or None


def _read_proc_mem_mb() -> tuple[float | None, float | None]:
    status_path = Path("/proc/self/status")
    rss_mb: float | None = None
    hwm_mb: float | None = None
    try:
        if status_path.is_file():
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    rss_mb = round(float(line.split()[1]) / 1024.0, 1)
                elif line.startswith("VmHWM:"):
                    hwm_mb = round(float(line.split()[1]) / 1024.0, 1)
    except (OSError, ValueError, IndexError):
        return None, None
    return rss_mb, hwm_mb


def _read_cgroup_mem_limit_mb() -> float | None:
    for p_str in (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ):
        p = Path(p_str)
        try:
            if p.is_file():
                raw = p.read_text(encoding="utf-8").strip()
                if raw == "max" or not raw.isdigit():
                    continue
                val = int(raw)
                # Ignore sentinel values representing "unlimited" (~2^63)
                if 0 < val < 10**14:
                    return round(val / (1024.0 * 1024.0), 1)
        except (OSError, ValueError):
            continue
    return None


def read_runtime_health(
    *,
    cpu_threads: int,
    max_concurrent_inferences: int,
    max_queue_depth: int,
    circuit_breaker_state: str,
    uptime_seconds: float,
) -> dict[str, Any]:
    """Return live hardware/memory metrics without ever raising on restricted hosts."""
    rss_mb, vm_hwm_mb = _read_proc_mem_mb()
    return {
        "cpu_model": _read_cpu_model(),
        "cpu_threads": cpu_threads,
        "max_concurrent_inferences": max_concurrent_inferences,
        "max_queue_depth": max_queue_depth,
        "circuit_breaker_state": circuit_breaker_state,
        "rss_mb": rss_mb,
        "vm_hwm_mb": vm_hwm_mb,
        "mem_limit_mb": _read_cgroup_mem_limit_mb(),
        "uptime_seconds": round(max(0.0, uptime_seconds), 1),
    }
