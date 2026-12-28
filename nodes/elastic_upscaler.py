"""Elastic Micro-Batch Upscaler (OOM Self-Healing) node for ComfyUI.

Solves the most common crash in video & batch upscaling workflows: passing 49-81 video
frames directly into `ImageUpscaleWithModel` triggers CUDA Out-Of-Memory.

This node attempts `initial_chunk_size` for maximum throughput, automatically catches
CUDA/MPS OOM errors, flushes cached VRAM, halves chunk size (`32 -> 16 -> 8 -> 4 -> 2 -> 1`),
preserves already-upscaled frames on CPU RAM, and remembers the learned safe chunk size
so subsequent clips run seamlessly without hitting OOM again.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, Tuple

import torch

if __package__ and "." in __package__:
    from ..core.elastic_runner import GLOBAL_SAFE_CHUNK_CACHE, run_elastic_microbatch
else:
    from core.elastic_runner import GLOBAL_SAFE_CHUNK_CACHE, run_elastic_microbatch


def _get_comfy_device() -> torch.device:
    try:
        import comfy.model_management as mm  # type: ignore

        return mm.get_torch_device()
    except ImportError:
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")


def _upscale_chunk_with_model(upscale_model: Any, chunk_bhwc: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Run a ComfyUI Spandrel/PyTorch upscale model on a (B, H, W, C) image chunk."""
    in_img = chunk_bhwc[..., :3].permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        out = upscale_model(in_img)
    return out.clamp(0.0, 1.0).permute(0, 2, 3, 1).to(dtype=chunk_bhwc.dtype)


class ElasticBatchUpscaler:
    """Self-healing micro-batch model upscaler that never aborts long video batches on OOM."""

    CATEGORY = "VideoFlow Guard/OOM Resilience"
    FUNCTION = "upscale"
    RETURN_TYPES = ("IMAGE", "INT", "INT", "STRING")
    RETURN_NAMES = ("upscaled_images", "learned_chunk_size", "oom_recoveries", "telemetry_json")

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "upscale_model": ("UPSCALE_MODEL",),
                "images": ("IMAGE",),
                "initial_chunk_size": ("INT", {"default": 16, "min": 1, "max": 128, "step": 1}),
                "remember_safe_chunk": ("BOOLEAN", {"default": True}),
                "unload_model_after": ("BOOLEAN", {"default": True}),
            }
        }

    def upscale(
        self,
        upscale_model: Any,
        images: torch.Tensor,
        initial_chunk_size: int = 16,
        remember_safe_chunk: bool = True,
        unload_model_after: bool = True,
    ) -> Tuple[torch.Tensor, int, int, str]:
        device = _get_comfy_device()
        model_name = type(upscale_model).__name__
        h, w = int(images.shape[1]), int(images.shape[2])
        cache_key = f"upscale:{model_name}:{h}x{w}:{device}"

        t0 = time.perf_counter()
        if hasattr(upscale_model, "to"):
            upscale_model.to(device)

        try:
            stitched, stats = run_elastic_microbatch(
                batch_tensor=images,
                chunk_fn=lambda sub: _upscale_chunk_with_model(upscale_model, sub, device),
                initial_chunk_size=initial_chunk_size,
                min_chunk_size=1,
                cache_key=cache_key,
                use_cache=remember_safe_chunk,
                chunk_cache=GLOBAL_SAFE_CHUNK_CACHE,
                offload_outputs_to_cpu=True,
            )
        finally:
            if unload_model_after and hasattr(upscale_model, "to"):
                upscale_model.to(torch.device("cpu"))
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        elapsed_sec = round(time.perf_counter() - t0, 3)
        fps = round(stats.total_items / max(1e-4, elapsed_sec), 2)

        report = json.dumps(
            {
                "model": model_name,
                "device": str(device),
                "input_shape": list(images.shape),
                "output_shape": list(stitched.shape),
                "initial_chunk_size": stats.initial_chunk_size,
                "learned_safe_chunk_size": stats.final_chunk_size,
                "used_cached_chunk_size": stats.used_cached_chunk_size,
                "oom_recoveries": stats.oom_recoveries,
                "chunks_executed": stats.chunks_executed,
                "elapsed_sec": elapsed_sec,
                "throughput_fps": fps,
            },
            ensure_ascii=False,
            indent=2,
        )
        return (stitched, stats.final_chunk_size, stats.oom_recoveries, report)
