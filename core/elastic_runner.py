"""Self-healing OOM micro-batch execution engine with learned safe chunk caching."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch


def is_oom_error(exc: BaseException) -> bool:
    """Identify CUDA/HIP/MPS out-of-memory exceptions reliably across PyTorch versions."""
    if isinstance(exc, MemoryError):
        return True
    if hasattr(torch.cuda, "OutOfMemoryError") and isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    oom_markers = (
        "out of memory",
        "cuda out of memory",
        "hip out of memory",
        "mps backend out of memory",
        "cublas_status_alloc_failed",
        "alloc_failed",
    )
    return any(marker in msg for marker in oom_markers)


def emergency_free_vram() -> List[str]:
    """Release cached allocator blocks and ComfyUI soft caches upon OOM."""
    actions: List[str] = []
    try:
        import comfy.model_management as mm  # type: ignore

        if hasattr(mm, "soft_empty_cache"):
            mm.soft_empty_cache()
            actions.append("comfy.soft_empty_cache")
    except ImportError:
        pass

    gc.collect()
    actions.append("gc.collect")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        actions.append("torch.cuda.empty_cache")
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
            actions.append("torch.cuda.ipc_collect")
    elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
        actions.append("torch.mps.empty_cache")

    return actions


@dataclass
class ElasticRunStats:
    total_items: int
    initial_chunk_size: int
    final_chunk_size: int
    oom_recoveries: int
    chunks_executed: int
    used_cached_chunk_size: bool


class SafeChunkCache:
    """Remembers the largest OOM-free chunk size per workload signature."""

    def __init__(self) -> None:
        self._limits: Dict[str, int] = {}

    def get(self, key: str, default: int) -> Tuple[int, bool]:
        if key in self._limits:
            return min(default, self._limits[key]), True
        return default, False

    def record(self, key: str, safe_chunk: int) -> None:
        self._limits[key] = max(1, int(safe_chunk))

    def clear(self) -> None:
        self._limits.clear()


GLOBAL_SAFE_CHUNK_CACHE = SafeChunkCache()


def run_elastic_microbatch(
    batch_tensor: torch.Tensor,
    chunk_fn: Callable[[torch.Tensor], torch.Tensor],
    initial_chunk_size: int = 16,
    min_chunk_size: int = 1,
    cache_key: Optional[str] = None,
    use_cache: bool = True,
    chunk_cache: SafeChunkCache = GLOBAL_SAFE_CHUNK_CACHE,
    offload_outputs_to_cpu: bool = True,
) -> Tuple[torch.Tensor, ElasticRunStats]:
    """Execute a heavy tensor batch transform with automatic OOM catch & chunk halving.

    Preserves all already-completed chunks when OOM strikes mid-batch, retries the failed
    slice at half chunk size down to `min_chunk_size`, and caches the learned safe chunk
    size so subsequent segments run smoothly without repeating OOM errors.
    """
    total = int(batch_tensor.shape[0])
    if total == 0:
        return batch_tensor, ElasticRunStats(0, initial_chunk_size, initial_chunk_size, 0, 0, False)

    requested = max(min_chunk_size, min(int(initial_chunk_size), total))
    used_cached = False
    chunk_size = requested
    if use_cache and cache_key:
        chunk_size, used_cached = chunk_cache.get(cache_key, requested)
        chunk_size = max(min_chunk_size, min(chunk_size, total))

    outputs: List[torch.Tensor] = []
    idx = 0
    oom_recoveries = 0
    chunks_executed = 0

    while idx < total:
        end = min(idx + chunk_size, total)
        sub_batch = batch_tensor[idx:end]
        try:
            res = chunk_fn(sub_batch)
            if offload_outputs_to_cpu and res.device.type != "cpu":
                res = res.detach().cpu()
            outputs.append(res)
            idx = end
            chunks_executed += 1
        except Exception as exc:
            if not is_oom_error(exc) or chunk_size <= min_chunk_size:
                raise
            oom_recoveries += 1
            emergency_free_vram()
            new_chunk = max(min_chunk_size, chunk_size // 2)
            if new_chunk == chunk_size:
                raise
            chunk_size = new_chunk
            if use_cache and cache_key:
                chunk_cache.record(cache_key, chunk_size)

    if use_cache and cache_key and oom_recoveries > 0:
        chunk_cache.record(cache_key, chunk_size)

    stitched = torch.cat(outputs, dim=0)
    stats = ElasticRunStats(
        total_items=total,
        initial_chunk_size=requested,
        final_chunk_size=chunk_size,
        oom_recoveries=oom_recoveries,
        chunks_executed=chunks_executed,
        used_cached_chunk_size=used_cached,
    )
    return stitched, stats
