"""Conservative GPU VRAM guard (target <= 6 GB, hard ceiling 14 GB, 900s x 3 wait).

Prevents OOM or contention with other GPU workloads:
- Targets <= 6.0 GiB process VRAM via torch.cuda.set_per_process_memory_fraction.
- Hard ceiling at 14.0 GiB total device usage.
- If projected usage > 16.0 GiB (GPU busy), pauses 900s and retries up to 3 attempts.
"""
from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class VramSnapshot:
    """Point-in-time GPU memory snapshot in GiB."""
    used_gb: float
    free_gb: float
    total_gb: float


def query_gpu_vram_gb() -> VramSnapshot | None:
    """Query GPU 0 VRAM in GiB via nvidia-smi (falls back to torch.cuda.mem_get_info)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        first = out.splitlines()[0]
        used_mb, free_mb, total_mb = (float(x.strip()) for x in first.split(","))
        return VramSnapshot(used_gb=used_mb / 1024.0, free_gb=free_mb / 1024.0, total_gb=total_mb / 1024.0)
    except Exception:
        pass

    try:
        import torch
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info(0)
            used_b = total_b - free_b
            return VramSnapshot(
                used_gb=used_b / (1024.0 ** 3),
                free_gb=free_b / (1024.0 ** 3),
                total_gb=total_b / (1024.0 ** 3),
            )
    except Exception:
        pass
    return None


def acquire_vram_budget(
    *,
    target_gb: float = 6.0,
    hard_ceiling_gb: float = 14.0,
    total_limit_gb: float = 16.0,
    max_preloaded_gb: float = 4.0,
    wait_seconds: float = 900.0,
    max_attempts: int = 3,
    probe_fn: Callable[[], VramSnapshot | None] = query_gpu_vram_gb,
    sleep_fn: Callable[[float], None] = time.sleep,
    apply_torch_cap: bool = True,
) -> VramSnapshot | None:
    """Ensure GPU has headroom for target_gb and is not already under >4GB VRAM pressure.

    Refuses to start if preloaded VRAM > max_preloaded_gb (4.0 GB), or if
    used_gb + target_gb exceeds hard_ceiling_gb (14.0 GB) / total_limit_gb (16.0 GB).
    Waits wait_seconds (default 900s) and re-checks up to max_attempts (default 3) times.
    """
    for attempt in range(1, max_attempts + 1):
        snap = probe_fn()
        if snap is None:
            return None

        projected = snap.used_gb + target_gb
        if (
            snap.used_gb <= max_preloaded_gb
            and projected <= hard_ceiling_gb
            and snap.free_gb >= target_gb
        ):
            if apply_torch_cap:
                try:
                    import torch
                    if torch.cuda.is_available() and snap.total_gb > 0:
                        frac = min(1.0, max(0.05, target_gb / snap.total_gb))
                        torch.cuda.set_per_process_memory_fraction(frac, 0)
                except Exception:
                    pass
            return snap

        reason = (
            f"preloaded={snap.used_gb:.2f}GB>{max_preloaded_gb:.2f}GB"
            if snap.used_gb > max_preloaded_gb
            else f"projected={projected:.2f}GB>ceiling={hard_ceiling_gb:.2f}GB"
        )
        msg = (
            f"[vram_guard] attempt {attempt}/{max_attempts}: {reason} "
            f"(free={snap.free_gb:.2f}GB, limit={total_limit_gb:.2f}GB)"
        )
        print(msg, flush=True)
        if attempt < max_attempts:
            sleep_fn(wait_seconds)

    raise RuntimeError(
        f"VRAM budget unavailable after {max_attempts} attempts "
        f"(max_preloaded={max_preloaded_gb:.2f}GB, target={target_gb:.2f}GB, ceiling={hard_ceiling_gb:.2f}GB)"
    )


def select_training_device(
    *,
    target_gb: float = 6.0,
    hard_ceiling_gb: float = 14.0,
    max_preloaded_gb: float = 4.0,
    allow_cpu_fallback: bool = True,
    probe_fn: Callable[[], VramSnapshot | None] = query_gpu_vram_gb,
) -> str:
    """Return 'cuda' when GPU has <=max_preloaded_gb and headroom, else 'cpu' if allowed."""
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
    except Exception:
        cuda_ok = False
    if not cuda_ok:
        return "cpu"
    try:
        acquire_vram_budget(
            target_gb=target_gb,
            hard_ceiling_gb=hard_ceiling_gb,
            max_preloaded_gb=max_preloaded_gb,
            max_attempts=1,
            probe_fn=probe_fn,
            apply_torch_cap=True,
        )
        return "cuda"
    except RuntimeError:
        if allow_cpu_fallback:
            print("[vram_guard] GPU in use or over budget -> falling back to CPU", flush=True)
            return "cpu"
        raise
