"""Anchor Color & Exposure Lock node (CIE Lab Reinhard Anti-Drift).

Locks multi-segment generated clips back to the original Clip 1 anchor image in
perceptual CIE Lab space, eliminating cumulative yellow/green color drift and
contrast collapse across chained Wan / HunyuanVideo / CogVideoX segments.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Tuple

import torch

if __package__ and "." in __package__:
    from ..core.video_metrics import compute_delta_e_drift, reinhard_lab_color_match
else:
    from core.video_metrics import compute_delta_e_drift, reinhard_lab_color_match


class AnchorColorExposureLock:
    """Suppresses cumulative color & exposure drift across chained video segments in CIE Lab space."""

    CATEGORY = "VideoFlow Guard/Continuity"
    FUNCTION = "lock_color"
    RETURN_TYPES = ("IMAGE", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = ("corrected_frames", "delta_e_before", "delta_e_after", "drift_report_json")

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "frames": ("IMAGE",),
                "anchor_reference": ("IMAGE",),
                "strength": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.05}),
                "luminance_weight": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05}),
                "temporal_ramp": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 0.5, "step": 0.05}),
            }
        }

    def lock_color(
        self,
        frames: torch.Tensor,
        anchor_reference: torch.Tensor,
        strength: float = 0.75,
        luminance_weight: float = 0.65,
        temporal_ramp: float = 0.15,
    ) -> Tuple[torch.Tensor, float, float, str]:
        before_de = compute_delta_e_drift(frames, anchor_reference)
        corrected = reinhard_lab_color_match(
            frames_bhwc=frames,
            anchor_bhwc=anchor_reference,
            strength=strength,
            luminance_weight=luminance_weight,
            temporal_ramp=temporal_ramp,
        )
        after_de = compute_delta_e_drift(corrected, anchor_reference)

        mean_before = round(float(before_de.mean().item()), 3)
        mean_after = round(float(after_de.mean().item()), 3)
        reduction_pct = (
            round((1.0 - mean_after / mean_before) * 100.0, 2) if mean_before > 1e-6 else 0.0
        )

        report = json.dumps(
            {
                "frame_count": int(frames.shape[0]),
                "strength": strength,
                "luminance_weight": luminance_weight,
                "temporal_ramp": temporal_ramp,
                "delta_e_before_mean": mean_before,
                "delta_e_before_max": round(float(before_de.max().item()), 3),
                "delta_e_after_mean": mean_after,
                "delta_e_after_max": round(float(after_de.max().item()), 3),
                "drift_reduction_pct": reduction_pct,
            },
            ensure_ascii=False,
            indent=2,
        )
        return (corrected, mean_before, mean_after, report)
