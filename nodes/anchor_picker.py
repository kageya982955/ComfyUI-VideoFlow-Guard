"""Smart Anchor Frame Picker node for multi-segment I2V video chaining.

Scans the tail window of a generated video clip, scores frames by Laplacian sharpness,
inter-frame motion stability, and non-corrupt health, then outputs:
- anchor_frame: The cleanest, sharpest handoff frame (1, H, W, C) for the next I2V segment.
- trimmed_clip: The input clip sliced right up to the chosen anchor (zero blurry tail / zero duplicate frame).
- anchor_index: Exact 0-based frame index selected.
- debug_strip: Visual thumbnail strip of the tail window with the winning frame highlighted in green.
- report_json: Detailed per-frame sharpness/motion/health scores.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Tuple

import torch

if __package__ and "." in __package__:
    from ..core.video_metrics import (
        compute_frame_sharpness,
        compute_motion_deltas,
        detect_corrupt_frames,
        make_contact_strip,
    )
else:
    from core.video_metrics import (
        compute_frame_sharpness,
        compute_motion_deltas,
        detect_corrupt_frames,
        make_contact_strip,
    )


class SmartAnchorFramePicker:
    """Selects the sharpest, most stable tail frame for seamless long-video I2V continuation."""

    CATEGORY = "VideoFlow Guard/Continuity"
    FUNCTION = "pick_anchor"
    RETURN_TYPES = ("IMAGE", "IMAGE", "INT", "IMAGE", "STRING")
    RETURN_NAMES = ("anchor_frame", "trimmed_clip", "anchor_index", "debug_strip", "report_json")

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "frames": ("IMAGE",),
                "tail_window": ("INT", {"default": 8, "min": 1, "max": 64, "step": 1}),
                "sharpness_weight": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05}),
                "stability_weight": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05}),
                "recency_weight": ("FLOAT", {"default": 0.10, "min": 0.0, "max": 1.0, "step": 0.05}),
                "trim_mode": (["exclude_anchor", "include_anchor"], {"default": "exclude_anchor"}),
            }
        }

    def pick_anchor(
        self,
        frames: torch.Tensor,
        tail_window: int = 8,
        sharpness_weight: float = 0.65,
        stability_weight: float = 0.25,
        recency_weight: float = 0.10,
        trim_mode: str = "exclude_anchor",
    ) -> Tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, str]:
        total = int(frames.shape[0])
        if total == 0:
            raise ValueError("Input `frames` tensor is empty.")

        window = max(1, min(int(tail_window), total))
        start_idx = total - window
        tail_frames = frames[start_idx:]

        sharpness = compute_frame_sharpness(tail_frames)
        corrupt = detect_corrupt_frames(tail_frames)

        # Measure local motion around each tail frame (lower delta = steadier handoff frame).
        context_start = max(0, start_idx - 1)
        deltas = compute_motion_deltas(frames[context_start:])
        if window == 1:
            local_motion = torch.zeros(1, device=frames.device, dtype=torch.float32)
        else:
            if context_start < start_idx:
                # deltas has length `window` corresponding directly to each tail frame vs its predecessor
                local_motion = deltas[:window]
            else:
                # start_idx == 0: frame 0 uses delta[0]
                local_motion = torch.cat([deltas[:1], deltas], dim=0)[:window]

        def _norm(v: torch.Tensor) -> torch.Tensor:
            vmin = v.min()
            vmax = v.max()
            if (vmax - vmin).item() < 1e-8:
                return torch.ones_like(v)
            return (v - vmin) / (vmax - vmin)

        sharp_norm = _norm(sharpness)
        stability_norm = 1.0 - _norm(local_motion)
        recency_norm = (
            torch.linspace(0.0, 1.0, steps=window, device=frames.device, dtype=torch.float32)
            if window > 1
            else torch.ones(1, device=frames.device, dtype=torch.float32)
        )

        combined = (
            sharpness_weight * sharp_norm
            + stability_weight * stability_norm
            + recency_weight * recency_norm
        )

        # Penalize corrupted/black/NaN frames heavily unless every frame in the window is corrupt.
        if not bool(corrupt.all().item()):
            combined = torch.where(corrupt, torch.full_like(combined, -1e6), combined)

        local_best = int(torch.argmax(combined).item())
        anchor_index = start_idx + local_best
        anchor_frame = frames[anchor_index : anchor_index + 1]

        if trim_mode == "exclude_anchor":
            trim_end = max(1, anchor_index)
        else:
            trim_end = anchor_index + 1
        trimmed_clip = frames[:trim_end]

        debug_strip = make_contact_strip(tail_frames, highlight_index=local_best)

        candidates = []
        for i in range(window):
            candidates.append(
                {
                    "global_index": start_idx + i,
                    "sharpness": round(float(sharpness[i].item()), 6),
                    "motion_delta": round(float(local_motion[i].item()), 6),
                    "corrupt": bool(corrupt[i].item()),
                    "score": round(float(combined[i].item()), 4),
                    "selected": i == local_best,
                }
            )

        report = json.dumps(
            {
                "total_frames": total,
                "tail_window": window,
                "selected_anchor_index": anchor_index,
                "trimmed_clip_frames": int(trimmed_clip.shape[0]),
                "trim_mode": trim_mode,
                "candidates": candidates,
            },
            ensure_ascii=False,
            indent=2,
        )
        return (anchor_frame, trimmed_clip, anchor_index, debug_strip, report)
