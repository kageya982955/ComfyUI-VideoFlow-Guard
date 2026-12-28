"""Generate a visual algorithmic verification demo image for the README.

Demonstrates:
1. Row 1: Progressive multi-segment yellow/exposure drift (Before AnchorColorExposureLock)
2. Row 2: Stabilized frames locked to Clip 1 Anchor in CIE Lab space (After AnchorColorExposureLock)
3. Row 3: SmartAnchorFramePicker tail-window scan (green border marks cleanest non-blurry anchor)
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from nodes.anchor_picker import SmartAnchorFramePicker
from nodes.color_lock import AnchorColorExposureLock


def _make_scene_frame(h: int = 144, w: int = 192, shift: float = 0.0) -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    sky = torch.stack(
        [
            0.18 + 0.16 * (1 - yy),
            0.35 + 0.22 * (1 - yy),
            0.62 + 0.25 * (1 - yy),
        ],
        dim=-1,
    )
    # Moving neon geometric buildings + subject silhouette for crisp edge sharpness
    grid = (((torch.floor((xx + shift) * 14) + torch.floor(yy * 10)) % 2) * 0.22).unsqueeze(-1)
    horizon = (yy > 0.56).unsqueeze(-1).float()
    ground = torch.stack(
        [
            0.22 + 0.30 * torch.sin((xx + shift) * 8.0).abs(),
            0.24 + 0.20 * yy,
            0.30 + 0.25 * (1 - xx),
        ],
        dim=-1,
    )
    img = sky * (1 - horizon) + (ground + grid * 0.45) * horizon
    # Crisp circular sun/lamp landmark
    dist = torch.sqrt((xx - (0.35 + shift * 0.6)) ** 2 + (yy - 0.32) ** 2)
    sun_mask = (dist < 0.11).unsqueeze(-1).float()
    img = img * (1 - sun_mask) + torch.tensor([0.96, 0.88, 0.72]) * sun_mask
    return img.clamp(0.0, 1.0)


def _tensor_to_pil(t_hwc: torch.Tensor) -> Image.Image:
    h, w, _ = t_hwc.shape
    raw = bytes(t_hwc.clamp(0, 1).mul(255).byte().cpu().contiguous().view(-1).tolist())
    return Image.frombytes("RGB", (w, h), raw)


def main() -> None:
    anchor = _make_scene_frame(144, 192, shift=0.0).unsqueeze(0)

    # Build 6 progressively drifted frames (simulating Clip 1 -> Clip 4 I2V chaining)
    drifted = []
    for i in range(6):
        f = _make_scene_frame(144, 192, shift=i * 0.04)
        drift = i * 0.045
        f[..., 0] = (f[..., 0] + drift * 1.15).clamp(0, 1)
        f[..., 1] = (f[..., 1] + drift * 0.65).clamp(0, 1)
        f[..., 2] = (f[..., 2] - drift * 1.35).clamp(0, 1)
        drifted.append(f)
    drifted_clip = torch.stack(drifted, dim=0)

    color_node = AnchorColorExposureLock()
    locked_clip, de_before, de_after, _ = color_node.lock_color(
        frames=drifted_clip,
        anchor_reference=anchor,
        strength=0.85,
        luminance_weight=0.75,
        temporal_ramp=0.15,
    )

    # Build 6 tail frames where frames 3,4 are motion-blurred and frame 5 is black/corrupt
    tail_list = []
    for i in range(6):
        f = _make_scene_frame(144, 192, shift=i * 0.03)
        if i in (3, 4):
            nchw = f.permute(2, 0, 1).unsqueeze(0)
            f = F.avg_pool2d(nchw, kernel_size=11, stride=1, padding=5).squeeze(0).permute(1, 2, 0)
        elif i == 5:
            f = torch.zeros_like(f)
        tail_list.append(f)
    tail_clip = torch.stack(tail_list, dim=0)
    picker_node = SmartAnchorFramePicker()
    _, _, best_idx, debug_strip, _ = picker_node.pick_anchor(frames=tail_clip, tail_window=6)

    # Assemble clean dark-themed showcase canvas
    pad = 16
    row_h = 144
    cell_w = 192
    canvas_w = pad * 2 + cell_w * 6 + 8 * 5
    header_h = 44
    canvas_h = pad + (header_h + row_h + pad) * 3

    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)

    rows = [
        (
            f"BEFORE: Uncorrected Multi-Segment Color Drift (Mean CIE76 Delta-E = {de_before:.2f})",
            [drifted_clip[i] for i in range(6)],
            None,
        ),
        (
            f"AFTER: AnchorColorExposureLock [CIE Lab] (Mean Delta-E = {de_after:.2f}, -{(1 - de_after/de_before)*100:.1f}% drift)",
            [locked_clip[i] for i in range(6)],
            None,
        ),
        (
            f"SMART ANCHOR PICKER: Tail Window Scan -> Auto-Selected Sharp Frame #{best_idx} (Avoids Blurry #3-#4 & Black #5)",
            None,
            debug_strip[0],
        ),
    ]

    y = pad
    for title, frames_row, strip_tensor in rows:
        draw.text((pad, y + 12), title, fill=(235, 240, 250))
        y += header_h
        if frames_row is not None:
            x = pad
            for fr in frames_row:
                canvas.paste(_tensor_to_pil(fr), (x, y))
                x += cell_w + 8
        elif strip_tensor is not None:
            strip_pil = _tensor_to_pil(strip_tensor).resize((canvas_w - pad * 2, row_h))
            canvas.paste(strip_pil, (pad, y))
        y += row_h + pad

    out_path = REPO_ROOT / "assets" / "videoflow_guard_demo.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Saved visual demo to {out_path} (Delta-E {de_before:.2f} -> {de_after:.2f}, anchor=#{best_idx})")


if __name__ == "__main__":
    main()
