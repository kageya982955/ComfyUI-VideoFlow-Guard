# ComfyUI-VideoFlow-Guard

**Zero-dependency PyTorch custom nodes for long-video multi-segment continuity & OOM self-healing batch upscaling in ComfyUI** (built for **Wan 2.1/2.2, HunyuanVideo, CogVideoX, AnimateDiff**, and character-consistent I2V pipelines).

![VideoFlow Guard Demo](assets/videoflow_guard_demo.png)

---

## Why This Exists (Unsolved Real-World Pain Points)

Chaining multiple video segments (`Clip 1 -> last frame -> Clip 2 -> Clip 3 -> 4x Upscale`) breaks in four frustrating ways:

| Common Failure in Video Workflows | How **VideoFlow Guard** Fixes It |
| :--- | :--- |
| **Blurry / corrupted last frame ruins Clip 2** | `SmartAnchorFramePicker` scans the tail window (Laplacian sharpness + motion stability + NaN/black-frame filter), picks the sharpest handoff frame, and trims `Clip 1` cleanly so there are zero duplicate or smeared frames. |
| **Yellow / contrast drift by Clip 3+** | `AnchorColorExposureLock` locks every chained segment back to Clip 1's original anchor in **CIE Lab** space (Reinhard perceptual statistics + optional `temporal_ramp`), cutting color drift by >75%. |
| **Frozen / black / flickering clip wastes 20 min of GPU** | `ContinuityDriftGuard` measures Delta-E drift, static freeze, temporal flicker, and corrupt frames—then returns ComfyUI's native **`ExecutionBlocker`** to short-circuit downstream upscaling or further segments. |
| **81-frame video upscaling crashes with CUDA OOM** | `ElasticBatchUpscaler` runs fast micro-batches, **catches `CUDA OutOfMemoryError` mid-run**, flushes VRAM, halves chunk size (`16 -> 8 -> 4 -> 2 -> 1`) without losing finished frames, and **caches the learned safe chunk size** for future segments. |
| **Dependency hell (`requirements.txt` conflicts)** | **Zero external pip dependencies**—100% vectorized pure PyTorch + Python stdlib already shipped with ComfyUI. |

---

## Architecture Overview

```mermaid
flowchart LR
    A["Clip 1 Original Anchor"] --> D["VFG_AnchorColorExposureLock\n(CIE Lab Anti-Drift + Ramp)"]
    B["Segment 1 Video Frames"] --> C["VFG_SmartAnchorFramePicker\n(Sharpest Tail Frame + Clean Trim)"]
    C -- "anchor_frame" --> I2V["Next I2V Segment\n(Wan / HunyuanVideo / CogVideoX)"]
    I2V --> D
    D --> E["VFG_ContinuityDriftGuard\n(Freeze / Flicker / Drift / NaN -> ExecutionBlocker)"]
    C -- "trimmed_clip" --> F["VFG_TemporalSeamCrossfade\n(Cosine Stitch + Seam QA Strip)"]
    E -- "passed_frames" --> F
    F --> G["VFG_ElasticBatchUpscaler\n(OOM Self-Healing Micro-Batch 16->8->4)"]
    G --> H["Final 4x Long Video"]
```

---

## Included Nodes (`VideoFlow Guard/`)

1. **`VFG_SmartAnchorFramePicker` — Smart Anchor Frame Picker**
   - Weighted scoring over the tail window: `sharpness_weight` (Laplacian variance), `stability_weight` (low inter-frame motion blur), `recency_weight`, plus automatic penalty for NaN/dead-black frames.
   - Outputs `anchor_frame`, `trimmed_clip`, `anchor_index`, a visual `debug_strip` (green border highlights selected anchor), and JSON metrics.

2. **`VFG_AnchorColorExposureLock` — Anchor Color & Exposure Lock `[Lab]`**
   - Pure-PyTorch `sRGB <-> XYZ <-> CIE Lab` Reinhard statistical matching with separate chroma (`strength`) and exposure (`luminance_weight`) controls plus `temporal_ramp` to counteract accelerating late-frame drift.
   - Outputs `corrected_frames`, `delta_e_before`, `delta_e_after`, and `drift_report_json`.

3. **`VFG_ContinuityDriftGuard` — Continuity Drift & Freeze Guard**
   - Production circuit-breaker using ComfyUI's native `comfy_execution.graph.ExecutionBlocker`.
   - Checks CIE76 Delta-E color drift, static freeze (`mean_motion_delta`), luminance flicker jumps, and NaN/black-frame ratio.

4. **`VFG_TemporalSeamCrossfade` — Temporal Seam Crossfade & QA Strip**
   - Cosine or linear overlap stitching with optional seam-boundary exposure leveling (`match_seam_exposure`) plus a 7-frame `seam_qa_strip` centered right on the cut point.

5. **`VFG_ElasticBatchUpscaler` — Elastic Micro-Batch Upscaler `[OOM-Safe]`**
   - Wraps any `UPSCALE_MODEL` (RealESRGAN, 4x-UltraSharp, SwinIR, etc.).
   - Offloads completed chunks to CPU RAM, catches OOM dynamically, halves chunk size until safe, and memorizes the safe chunk limit per `(model, H, W, device)`.

---

## Production Reference Workflows

- [`workflows/01_multi_segment_video_antidrift_upscale.json`](workflows/01_multi_segment_video_antidrift_upscale.json): Multi-segment HunyuanVideo/Wan FP8 anti-drift chaining + circuit breaker + OOM-safe 4x upscaling.
- [`workflows/02_character_consistency_to_video_continuity.json`](workflows/02_character_consistency_to_video_continuity.json): SDXL + IP-Adapter FaceID Plus v2 + ControlNet OpenPose character anchor generation with color lock and quality gating.

---

## Installation

Zero extra Python dependencies required:

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/kageya982955/ComfyUI-VideoFlow-Guard.git
```

Restart ComfyUI — nodes appear under **`VideoFlow Guard/`**.

---

## Running Tests (Verified with Real PyTorch Tensors)

```bash
uv run --with pytest --with torch pytest -v
```

---

## License

MIT License. See [LICENSE](LICENSE).
