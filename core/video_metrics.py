"""Pure-PyTorch vectorized color space (sRGB <-> CIE Lab) and video frame metrics.

Zero external dependencies beyond PyTorch (already shipped with ComfyUI).
All ComfyUI IMAGE tensors follow shape (B, H, W, C) with float32 values in [0, 1].
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def _srgb_to_linear(rgb: torch.Tensor) -> torch.Tensor:
    rgb = rgb.clamp(0.0, 1.0)
    return torch.where(rgb <= 0.04045, rgb / 12.92, torch.pow((rgb + 0.055) / 1.055, 2.4))


def _linear_to_srgb(linear: torch.Tensor) -> torch.Tensor:
    linear = linear.clamp(0.0, 1.0)
    return torch.where(
        linear <= 0.0031308,
        linear * 12.92,
        1.055 * torch.pow(linear.clamp(min=1e-12), 1.0 / 2.4) - 0.055,
    ).clamp(0.0, 1.0)


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """Convert (..., 3) sRGB tensor in [0, 1] to CIE Lab (D65 illuminant)."""
    lin = _srgb_to_linear(rgb.float())
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]

    # sRGB to CIE XYZ (D65)
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 0.008856
    kappa = 903.3

    def _f(t: torch.Tensor) -> torch.Tensor:
        return torch.where(t > eps, torch.pow(t.clamp(min=1e-12), 1.0 / 3.0), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return torch.stack([L, a, b_ch], dim=-1)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Convert (..., 3) CIE Lab tensor back to sRGB in [0, 1]."""
    L, a, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = fy + (a / 500.0)
    fz = fy - (b_ch / 200.0)

    eps = 0.008856
    kappa = 903.3

    def _finv(f: torch.Tensor) -> torch.Tensor:
        f3 = f ** 3
        return torch.where(f3 > eps, f3, (116.0 * f - 16.0) / kappa)

    x = _finv(fx) * 0.95047
    y = torch.where(L > kappa * eps, ((L + 16.0) / 116.0) ** 3, L / kappa) * 1.00000
    z = _finv(fz) * 1.08883

    r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    return _linear_to_srgb(torch.stack([r, g, b], dim=-1))


def compute_lab_stats(images_bhwc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return per-channel (mean, std) in CIE Lab space across spatial dimensions."""
    lab = rgb_to_lab(images_bhwc[..., :3])
    mean = lab.mean(dim=(1, 2), keepdim=True)
    std = lab.std(dim=(1, 2), unbiased=False, keepdim=True).clamp(min=1e-4)
    return mean, std


def reinhard_lab_color_match(
    frames_bhwc: torch.Tensor,
    anchor_bhwc: torch.Tensor,
    strength: float = 0.75,
    luminance_weight: float = 0.65,
    temporal_ramp: float = 0.0,
) -> torch.Tensor:
    """Align video frames to an anchor reference in CIE Lab space to suppress multi-clip color drift.

    Args:
        frames_bhwc: Video tensor of shape (B, H, W, C) in [0, 1].
        anchor_bhwc: Reference anchor frame(s) of shape (1+, H, W, C) in [0, 1].
        strength: Base correction strength in [0, 1] for chroma (a, b) channels.
        luminance_weight: Relative weight applied to the L (exposure/contrast) channel.
        temporal_ramp: Additional strength added progressively from frame 0 -> frame B-1
                       (counteracts cumulative drift toward the end of long diffusion windows).
    """
    orig_dtype = frames_bhwc.dtype
    rgb = frames_bhwc[..., :3].float()
    alpha = frames_bhwc[..., 3:] if frames_bhwc.shape[-1] > 3 else None

    src_lab = rgb_to_lab(rgb)
    ref_lab = rgb_to_lab(anchor_bhwc[:1, ..., :3].float())

    src_mean = src_lab.mean(dim=(1, 2), keepdim=True)
    src_std = src_lab.std(dim=(1, 2), unbiased=False, keepdim=True).clamp(min=1e-4)
    ref_mean = ref_lab.mean(dim=(1, 2), keepdim=True)
    ref_std = ref_lab.std(dim=(1, 2), unbiased=False, keepdim=True).clamp(min=1e-4)

    # Cap std ratio to avoid blowing up noise on flat/low-contrast frames.
    std_ratio = (ref_std / src_std).clamp(0.5, 2.0)
    matched_lab = (src_lab - src_mean) * std_ratio + ref_mean

    batch = rgb.shape[0]
    if batch > 1 and temporal_ramp > 0.0:
        ramp = torch.linspace(0.0, temporal_ramp, steps=batch, device=rgb.device, dtype=torch.float32)
    else:
        ramp = torch.zeros(batch, device=rgb.device, dtype=torch.float32)

    eff_chroma = (strength + ramp).clamp(0.0, 1.0).view(batch, 1, 1, 1)
    eff_luma = (eff_chroma * luminance_weight).clamp(0.0, 1.0)

    weights = torch.cat([eff_luma, eff_chroma, eff_chroma], dim=-1)
    blended_lab = src_lab * (1.0 - weights) + matched_lab * weights
    out_rgb = lab_to_rgb(blended_lab).to(orig_dtype)

    if alpha is not None:
        return torch.cat([out_rgb, alpha], dim=-1)
    return out_rgb


def compute_frame_sharpness(frames_bhwc: torch.Tensor) -> torch.Tensor:
    """Compute Laplacian variance sharpness score per frame -> shape (B,)."""
    rgb = frames_bhwc[..., :3].float()
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    gray = gray.unsqueeze(1)  # (B, 1, H, W)

    kernel = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=frames_bhwc.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3)

    lap = F.conv2d(gray, kernel, padding=1)
    # Exclude 1px border artifacts
    if lap.shape[-2] > 2 and lap.shape[-1] > 2:
        lap = lap[:, :, 1:-1, 1:-1]
    return lap.var(dim=(1, 2, 3), unbiased=False)


def compute_motion_deltas(frames_bhwc: torch.Tensor) -> torch.Tensor:
    """Compute mean absolute pixel difference between consecutive frames -> shape (B-1,)."""
    if frames_bhwc.shape[0] < 2:
        return torch.zeros(0, device=frames_bhwc.device, dtype=torch.float32)
    rgb = frames_bhwc[..., :3].float()
    diffs = (rgb[1:] - rgb[:-1]).abs()
    return diffs.mean(dim=(1, 2, 3))


def compute_delta_e_drift(frames_bhwc: torch.Tensor, anchor_bhwc: torch.Tensor) -> torch.Tensor:
    """Compute per-frame CIE76 Delta-E mean color distance relative to anchor -> shape (B,)."""
    src_mean, _ = compute_lab_stats(frames_bhwc)
    ref_mean, _ = compute_lab_stats(anchor_bhwc[:1])
    delta = src_mean.squeeze(1).squeeze(1) - ref_mean.squeeze(1).squeeze(1)
    return torch.linalg.norm(delta, dim=-1)


def detect_corrupt_frames(
    frames_bhwc: torch.Tensor,
    black_luma_threshold: float = 0.015,
    flat_std_threshold: float = 0.005,
) -> torch.Tensor:
    """Return boolean mask (B,) where True marks NaN/Inf, near-black, or flat corrupted frames."""
    rgb = frames_bhwc[..., :3].float()
    has_nonfinite = (~torch.isfinite(rgb)).any(dim=(1, 2, 3))
    safe_rgb = torch.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0)
    mean_luma = safe_rgb.mean(dim=(1, 2, 3))
    std_luma = safe_rgb.std(dim=(1, 2, 3), unbiased=False)
    return has_nonfinite | (mean_luma < black_luma_threshold) | (std_luma < flat_std_threshold)


def make_contact_strip(
    frames_bhwc: torch.Tensor,
    highlight_index: int = -1,
    max_width: int = 256,
) -> torch.Tensor:
    """Create a horizontal diagnostic thumbnail strip (1, H_thumb, W_total, 3) with highlight border."""
    rgb = frames_bhwc[..., :3].float().clamp(0.0, 1.0)
    b, h, w, _ = rgb.shape
    scale = min(1.0, max_width / max(1, w))
    th = max(16, int(round(h * scale)))
    tw = max(16, int(round(w * scale)))

    nchw = rgb.permute(0, 3, 1, 2)
    resized = F.interpolate(nchw, size=(th, tw), mode="bilinear", align_corners=False)
    thumbs = resized.permute(0, 2, 3, 1).clone()  # (B, th, tw, 3)

    border = max(2, min(6, th // 24))
    for i in range(b):
        color = torch.tensor([0.1, 0.95, 0.35], device=thumbs.device) if i == highlight_index else torch.tensor([0.25, 0.25, 0.25], device=thumbs.device)
        thumbs[i, :border, :, :] = color
        thumbs[i, -border:, :, :] = color
        thumbs[i, :, :border, :] = color
        thumbs[i, :, -border:, :] = color

    strip = torch.cat([thumbs[i] for i in range(b)], dim=1).unsqueeze(0)
    return strip.to(frames_bhwc.dtype)
