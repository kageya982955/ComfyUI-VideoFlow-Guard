"""Comprehensive PyTorch unit tests for ComfyUI-VideoFlow-Guard."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_package():
    spec = importlib.util.spec_from_file_location(
        "comfyui_videoflow_guard",
        REPO_ROOT / "__init__.py",
        submodule_search_locations=[str(REPO_ROOT)],
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["comfyui_videoflow_guard"] = mod
    spec.loader.exec_module(mod)
    return mod


pkg = _load_package()
NODE_CLASS_MAPPINGS = pkg.NODE_CLASS_MAPPINGS
NODE_DISPLAY_NAME_MAPPINGS = pkg.NODE_DISPLAY_NAME_MAPPINGS

from comfyui_videoflow_guard.core.elastic_runner import GLOBAL_SAFE_CHUNK_CACHE
from comfyui_videoflow_guard.core.video_metrics import lab_to_rgb, rgb_to_lab
from comfyui_videoflow_guard.nodes.anchor_picker import SmartAnchorFramePicker
from comfyui_videoflow_guard.nodes.color_lock import AnchorColorExposureLock
from comfyui_videoflow_guard.nodes.drift_guard import ContinuityDriftGuard, FallbackExecutionBlocker
from comfyui_videoflow_guard.nodes.elastic_upscaler import ElasticBatchUpscaler
from comfyui_videoflow_guard.nodes.seam_blender import TemporalSeamCrossfade


def _make_textured_frame(h: int = 64, w: int = 64, shift: float = 0.0) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.linspace(0, 1, h),
        torch.linspace(0, 1, w),
        indexing="ij",
    )
    checker = (((torch.floor((xx + shift) * 10) + torch.floor(yy * 10)) % 2) * 0.4 + 0.3)
    r = (checker * 0.85 + 0.1 * xx).clamp(0, 1)
    g = (checker * 0.70 + 0.15 * yy).clamp(0, 1)
    b = (checker * 0.65 + 0.2 * (1.0 - xx)).clamp(0, 1)
    return torch.stack([r, g, b], dim=-1)


def _box_blur(frame_hwc: torch.Tensor, k: int = 7) -> torch.Tensor:
    nchw = frame_hwc.permute(2, 0, 1).unsqueeze(0)
    blurred = F.avg_pool2d(nchw, kernel_size=k, stride=1, padding=k // 2)
    return blurred.squeeze(0).permute(1, 2, 0)


def test_comfyui_registry_contract():
    expected = {
        "VFG_SmartAnchorFramePicker",
        "VFG_AnchorColorExposureLock",
        "VFG_ContinuityDriftGuard",
        "VFG_TemporalSeamCrossfade",
        "VFG_ElasticBatchUpscaler",
    }
    assert set(NODE_CLASS_MAPPINGS.keys()) == expected
    assert set(NODE_DISPLAY_NAME_MAPPINGS.keys()) == expected
    for name, cls in NODE_CLASS_MAPPINGS.items():
        assert "required" in cls.INPUT_TYPES(), f"{name} missing required INPUT_TYPES"
        assert hasattr(cls, cls.FUNCTION), f"{name} missing method {cls.FUNCTION}"
        assert len(cls.RETURN_TYPES) == len(cls.RETURN_NAMES)


def test_lab_roundtrip_accuracy():
    torch.manual_seed(0)
    rgb = torch.rand(4, 32, 32, 3)
    reconstructed = lab_to_rgb(rgb_to_lab(rgb))
    max_err = (rgb - reconstructed).abs().max().item()
    assert max_err < 1e-4


def test_smart_anchor_picker_avoids_blurry_and_black_tail_frames():
    frames = []
    for i in range(10):
        f = _make_textured_frame(64, 64, shift=i * 0.02)
        if i in (7, 8):
            f = _box_blur(f, k=9)  # Blurry motion-smeared tail
        if i == 9:
            f = torch.zeros_like(f)  # Corrupt black last frame
        frames.append(f)
    clip = torch.stack(frames, dim=0)

    node = SmartAnchorFramePicker()
    anchor, trimmed, idx, debug_strip, report_json = node.pick_anchor(
        frames=clip,
        tail_window=5,
        sharpness_weight=0.75,
        stability_weight=0.15,
        recency_weight=0.10,
        trim_mode="exclude_anchor",
    )
    assert anchor.shape == (1, 64, 64, 3)
    assert idx in (5, 6), f"Expected sharp frame 5 or 6, got {idx}"
    assert trimmed.shape[0] == idx
    assert debug_strip.shape[0] == 1
    report = json.loads(report_json)
    assert report["selected_anchor_index"] == idx
    assert report["candidates"][-1]["corrupt"] is True


def test_anchor_color_lock_significantly_reduces_delta_e_drift():
    anchor = _make_textured_frame(64, 64).unsqueeze(0)
    # Simulate progressive yellow/dark drift across 8 generated frames
    drifted_list = []
    for i in range(8):
        drift = 0.05 + 0.025 * i
        f = anchor[0].clone()
        f[..., 0] = (f[..., 0] + drift * 1.1).clamp(0, 1)  # warmer red
        f[..., 1] = (f[..., 1] + drift * 0.7).clamp(0, 1)  # yellow tint
        f[..., 2] = (f[..., 2] - drift * 1.3).clamp(0, 1)  # blue drop
        drifted_list.append(f)
    drifted_clip = torch.stack(drifted_list, dim=0)

    node = AnchorColorExposureLock()
    corrected, de_before, de_after, report_json = node.lock_color(
        frames=drifted_clip,
        anchor_reference=anchor,
        strength=0.85,
        luminance_weight=0.75,
        temporal_ramp=0.15,
    )
    assert corrected.shape == drifted_clip.shape
    assert de_before > 12.0
    assert de_after < de_before * 0.30
    report = json.loads(report_json)
    assert report["drift_reduction_pct"] > 70.0


def test_continuity_drift_guard_passes_healthy_and_blocks_failures():
    node = ContinuityDriftGuard()

    # 1. Healthy moving clip -> PASS
    healthy = torch.stack([_make_textured_frame(48, 48, shift=i * 0.03) for i in range(6)], dim=0)
    out, passed, score, report_json = node.evaluate(frames=healthy, anchor_reference=healthy[:1])
    assert passed is True
    assert isinstance(out, torch.Tensor)
    assert score >= 85.0
    assert json.loads(report_json)["failures"] == []

    # 2. Frozen static clip -> BLOCK
    frozen = healthy[:1].repeat(6, 1, 1, 1)
    out_f, passed_f, _, report_f = node.evaluate(frames=frozen, anchor_reference=healthy[:1], block_on_fail=True)
    assert passed_f is False
    assert isinstance(out_f, FallbackExecutionBlocker)
    assert any("static_freeze" in msg for msg in json.loads(report_f)["failures"])

    # 3. Corrupt NaN/black clip -> BLOCK
    corrupt = healthy.clone()
    corrupt[2] = float("nan")
    corrupt[3] = 0.0
    out_c, passed_c, _, report_c = node.evaluate(frames=corrupt, anchor_reference=healthy[:1], block_on_fail=True)
    assert passed_c is False
    assert isinstance(out_c, FallbackExecutionBlocker)
    assert any("corrupt_frames" in msg for msg in json.loads(report_c)["failures"])


def test_temporal_seam_crossfade_stitches_and_creates_qa_strip():
    clip_a = torch.stack([_make_textured_frame(48, 48, shift=i * 0.02) for i in range(10)], dim=0)
    clip_b = torch.stack([_make_textured_frame(48, 48, shift=(i + 6) * 0.02) * 0.92 for i in range(10)], dim=0)

    node = TemporalSeamCrossfade()
    stitched, qa_strip, total_frames, report_json = node.stitch(
        clip_a=clip_a,
        clip_b=clip_b,
        overlap_frames=4,
        easing="cosine",
        match_seam_exposure=True,
    )
    assert total_frames == 16  # 10 + 10 - 4 overlap
    assert stitched.shape == (16, 48, 48, 3)
    assert qa_strip.shape[0] == 1
    report = json.loads(report_json)
    assert report["exposure_gain_applied"] > 1.0


class _SimulatedOOMUpscaleModel:
    """Mock 2x upscale model that throws CUDA OOM whenever batch > max_safe_batch."""

    def __init__(self, max_safe_batch: int = 4) -> None:
        self.max_safe_batch = max_safe_batch

    def to(self, _device):
        return self

    def __call__(self, x_nchw: torch.Tensor) -> torch.Tensor:
        if x_nchw.shape[0] > self.max_safe_batch:
            raise RuntimeError("CUDA out of memory. Tried to allocate 4.20 GiB")
        return F.interpolate(x_nchw, scale_factor=2.0, mode="bilinear", align_corners=False)


def test_elastic_batch_upscaler_self_heals_oom_and_caches_safe_chunk():
    GLOBAL_SAFE_CHUNK_CACHE.clear()
    model = _SimulatedOOMUpscaleModel(max_safe_batch=4)
    video_frames = torch.rand(18, 32, 32, 3)

    node = ElasticBatchUpscaler()
    # Run 1: starts at 16 -> OOM -> 8 -> OOM -> 4 -> succeeds!
    out1, learned1, recoveries1, report1_json = node.upscale(
        upscale_model=model,
        images=video_frames,
        initial_chunk_size=16,
        remember_safe_chunk=True,
        unload_model_after=True,
    )
    assert out1.shape == (18, 64, 64, 3)
    assert learned1 == 4
    assert recoveries1 == 2
    r1 = json.loads(report1_json)
    assert r1["used_cached_chunk_size"] is False

    # Verify bit-exact parity with direct safe 2x interpolation
    expected = F.interpolate(
        video_frames.permute(0, 3, 1, 2), scale_factor=2.0, mode="bilinear", align_corners=False
    ).permute(0, 2, 3, 1)
    assert torch.allclose(out1, expected, atol=1e-5)

    # Run 2: immediately uses cached chunk_size=4 -> ZERO OOM recoveries!
    out2, learned2, recoveries2, report2_json = node.upscale(
        upscale_model=model,
        images=video_frames,
        initial_chunk_size=16,
        remember_safe_chunk=True,
        unload_model_after=True,
    )
    assert out2.shape == (18, 64, 64, 3)
    assert learned2 == 4
    assert recoveries2 == 0
    assert json.loads(report2_json)["used_cached_chunk_size"] is True


def test_workflow_json_files_valid():
    wf_files = sorted((REPO_ROOT / "workflows").glob("*.json"))
    assert len(wf_files) >= 2
    for wf_path in wf_files:
        graph = json.loads(wf_path.read_text(encoding="utf-8"))
        class_types = {cfg["class_type"] for cfg in graph.values()}
        assert class_types & set(NODE_CLASS_MAPPINGS.keys()), f"{wf_path.name} uses no VFG nodes"
