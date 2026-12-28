"""Continuity Drift & Freeze Guard circuit-breaker node.

Evaluates a generated video clip for the four most common unsupervised failure modes:
1. Perceptual color drift (CIE76 Delta-E vs original anchor reference)
2. Frozen / static video output (mean consecutive motion delta below threshold)
3. Severe temporal flicker (sudden brightness spikes between adjacent frames)
4. Corrupt / NaN / dead-black frames

When a clip fails and `block_on_fail=True`, returns ComfyUI's native `ExecutionBlocker`
so expensive downstream segments, upscalers, or encoders short-circuit cleanly without wasting GPU time.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import torch

if __package__ and "." in __package__:
    from ..core.video_metrics import (
        compute_delta_e_drift,
        compute_motion_deltas,
        detect_corrupt_frames,
    )
else:
    from core.video_metrics import (
        compute_delta_e_drift,
        compute_motion_deltas,
        detect_corrupt_frames,
    )


class FallbackExecutionBlocker:
    """Standalone-compatible mirror of comfy_execution.graph.ExecutionBlocker for unit tests."""

    def __init__(self, message: Optional[str]) -> None:
        self.message = message


def make_execution_blocker(message: str) -> Any:
    try:
        from comfy_execution.graph import ExecutionBlocker  # type: ignore

        return ExecutionBlocker(message)
    except ImportError:
        return FallbackExecutionBlocker(message)


class ContinuityDriftGuard:
    """Quality & continuity circuit-breaker using ComfyUI ExecutionBlocker."""

    CATEGORY = "VideoFlow Guard/Quality Gate"
    FUNCTION = "evaluate"
    RETURN_TYPES = ("IMAGE", "BOOLEAN", "FLOAT", "STRING")
    RETURN_NAMES = ("passed_frames", "is_passed", "health_score", "qa_report_json")

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "frames": ("IMAGE",),
                "max_delta_e": ("FLOAT", {"default": 18.0, "min": 1.0, "max": 100.0, "step": 0.5}),
                "min_motion_delta": ("FLOAT", {"default": 0.002, "min": 0.0, "max": 0.2, "step": 0.001}),
                "max_flicker_jump": ("FLOAT", {"default": 0.22, "min": 0.02, "max": 1.0, "step": 0.01}),
                "max_corrupt_ratio": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01}),
                "block_on_fail": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "anchor_reference": ("IMAGE",),
            },
        }

    def evaluate(
        self,
        frames: torch.Tensor,
        max_delta_e: float = 18.0,
        min_motion_delta: float = 0.002,
        max_flicker_jump: float = 0.22,
        max_corrupt_ratio: float = 0.05,
        block_on_fail: bool = True,
        anchor_reference: Optional[torch.Tensor] = None,
    ) -> Tuple[Any, bool, float, str]:
        total = int(frames.shape[0])
        if total == 0:
            raise ValueError("Input `frames` tensor is empty.")

        corrupt_mask = detect_corrupt_frames(frames)
        corrupt_count = int(corrupt_mask.sum().item())
        corrupt_ratio = corrupt_count / float(total)

        safe_frames = torch.nan_to_num(frames[..., :3].float(), nan=0.0, posinf=1.0, neginf=0.0)
        motion_deltas = compute_motion_deltas(safe_frames)
        mean_motion = float(motion_deltas.mean().item()) if motion_deltas.numel() > 0 else 0.0

        # Flicker check: maximum abrupt frame-to-frame luminance jump
        luma = (0.299 * safe_frames[..., 0] + 0.587 * safe_frames[..., 1] + 0.114 * safe_frames[..., 2]).mean(
            dim=(1, 2)
        )
        max_luma_jump = float((luma[1:] - luma[:-1]).abs().max().item()) if total > 1 else 0.0

        ref = anchor_reference if anchor_reference is not None else frames[:1]
        delta_e = compute_delta_e_drift(safe_frames, ref)
        mean_delta_e = float(delta_e.mean().item())

        failures: List[str] = []
        if corrupt_ratio > max_corrupt_ratio:
            failures.append(
                f"corrupt_frames={corrupt_count}/{total} ({corrupt_ratio:.1%} > {max_corrupt_ratio:.1%})"
            )
        if total > 1 and mean_motion < min_motion_delta:
            failures.append(f"static_freeze (mean_motion={mean_motion:.5f} < {min_motion_delta:.5f})")
        if total > 1 and max_luma_jump > max_flicker_jump:
            failures.append(f"temporal_flicker (max_luma_jump={max_luma_jump:.4f} > {max_flicker_jump:.4f})")
        if mean_delta_e > max_delta_e:
            failures.append(f"color_drift (mean_delta_e={mean_delta_e:.2f} > {max_delta_e:.2f})")

        is_passed = len(failures) == 0

        # Composite 0..100 health score
        penalties = 0.0
        penalties += min(45.0, corrupt_ratio * 200.0)
        if mean_delta_e > max_delta_e * 0.5:
            penalties += min(30.0, max(0.0, (mean_delta_e - max_delta_e * 0.5) / max(1.0, max_delta_e) * 30.0))
        if total > 1 and mean_motion < min_motion_delta:
            penalties += 35.0
        if total > 1 and max_luma_jump > max_flicker_jump * 0.7:
            penalties += min(25.0, (max_luma_jump / max(0.01, max_flicker_jump)) * 20.0)
        health_score = round(max(0.0, 100.0 - penalties), 2)

        report = json.dumps(
            {
                "passed": is_passed,
                "health_score": health_score,
                "frame_count": total,
                "metrics": {
                    "corrupt_frames": corrupt_count,
                    "corrupt_ratio": round(corrupt_ratio, 4),
                    "mean_motion_delta": round(mean_motion, 6),
                    "max_luma_jump": round(max_luma_jump, 4),
                    "mean_delta_e": round(mean_delta_e, 3),
                },
                "thresholds": {
                    "max_delta_e": max_delta_e,
                    "min_motion_delta": min_motion_delta,
                    "max_flicker_jump": max_flicker_jump,
                    "max_corrupt_ratio": max_corrupt_ratio,
                },
                "failures": failures,
            },
            ensure_ascii=False,
            indent=2,
        )

        if not is_passed and block_on_fail:
            blocker = make_execution_blocker(
                f"[VideoFlow Guard] Downstream blocked due to continuity failure: {'; '.join(failures)}"
            )
            return (blocker, False, health_score, report)

        return (frames, is_passed, health_score, report)
