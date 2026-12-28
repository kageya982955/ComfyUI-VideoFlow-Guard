"""Temporal Seam Crossfade & QA Strip node.

Smoothly stitches two consecutive video segments with cosine-eased overlap blending
(and optional seam-boundary exposure leveling) plus generates a side-by-side seam
inspection thumbnail strip so you can visually verify zero jump/flash at the cut point.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

if __package__ and "." in __package__:
    from ..core.video_metrics import make_contact_strip
else:
    from core.video_metrics import make_contact_strip


class TemporalSeamCrossfade:
    """Stitches Clip A and Clip B with smooth cosine crossfade and outputs a seam QA strip."""

    CATEGORY = "VideoFlow Guard/Continuity"
    FUNCTION = "stitch"
    RETURN_TYPES = ("IMAGE", "IMAGE", "INT", "STRING")
    RETURN_NAMES = ("stitched_frames", "seam_qa_strip", "total_frames", "seam_report_json")

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "clip_a": ("IMAGE",),
                "clip_b": ("IMAGE",),
                "overlap_frames": ("INT", {"default": 4, "min": 0, "max": 32, "step": 1}),
                "easing": (["cosine", "linear"], {"default": "cosine"}),
                "match_seam_exposure": ("BOOLEAN", {"default": True}),
            }
        }

    def stitch(
        self,
        clip_a: torch.Tensor,
        clip_b: torch.Tensor,
        overlap_frames: int = 4,
        easing: str = "cosine",
        match_seam_exposure: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, int, str]:
        if clip_a.shape[0] == 0 or clip_b.shape[0] == 0:
            raise ValueError("Both `clip_a` and `clip_b` must contain at least 1 frame.")

        # Resize clip_b spatially if dimensions slightly differ
        if clip_a.shape[1:3] != clip_b.shape[1:3]:
            b_nchw = clip_b.permute(0, 3, 1, 2).float()
            b_resized = F.interpolate(
                b_nchw,
                size=(clip_a.shape[1], clip_a.shape[2]),
                mode="bilinear",
                align_corners=False,
            )
            clip_b = b_resized.permute(0, 2, 3, 1).to(clip_a.dtype)

        clip_b_adj = clip_b.float().clone()
        exposure_gain = 1.0
        if match_seam_exposure:
            a_end_luma = clip_a[-1:, ..., :3].float().mean().item()
            b_start_luma = clip_b_adj[:1, ..., :3].mean().item()
            if b_start_luma > 1e-4:
                exposure_gain = max(0.85, min(1.18, a_end_luma / b_start_luma))
                clip_b_adj[..., :3] = (clip_b_adj[..., :3] * exposure_gain).clamp(0.0, 1.0)

        ov = min(int(overlap_frames), int(clip_a.shape[0]), int(clip_b.shape[0]))
        if ov == 0:
            stitched = torch.cat([clip_a.float(), clip_b_adj], dim=0).to(clip_a.dtype)
            seam_center = int(clip_a.shape[0])
        else:
            t = torch.linspace(1.0 / (ov + 1), ov / (ov + 1), steps=ov, device=clip_a.device)
            if easing == "cosine":
                alpha = 0.5 * (1.0 - torch.cos(t * math.pi))
            else:
                alpha = t
            alpha = alpha.view(ov, 1, 1, 1)

            tail_a = clip_a[-ov:].float()
            head_b = clip_b_adj[:ov]
            blended = tail_a * (1.0 - alpha) + head_b * alpha

            parts = []
            if clip_a.shape[0] > ov:
                parts.append(clip_a[:-ov].float())
            parts.append(blended)
            if clip_b_adj.shape[0] > ov:
                parts.append(clip_b_adj[ov:])
            stitched = torch.cat(parts, dim=0).clamp(0.0, 1.0).to(clip_a.dtype)
            seam_center = int(clip_a.shape[0]) - ov + ov // 2

        total_frames = int(stitched.shape[0])
        strip_start = max(0, seam_center - 3)
        strip_end = min(total_frames, seam_center + 4)
        qa_slice = stitched[strip_start:strip_end]
        seam_qa_strip = make_contact_strip(qa_slice, highlight_index=seam_center - strip_start)

        report = json.dumps(
            {
                "clip_a_frames": int(clip_a.shape[0]),
                "clip_b_frames": int(clip_b.shape[0]),
                "overlap_frames": ov,
                "easing": easing,
                "exposure_gain_applied": round(exposure_gain, 4),
                "total_stitched_frames": total_frames,
                "seam_center_index": seam_center,
            },
            ensure_ascii=False,
            indent=2,
        )
        return (stitched, seam_qa_strip, total_frames, report)
