# ComfyUI-VideoFlow-Guard

**Zero-dependency PyTorch custom nodes for long-video multi-segment continuity & OOM self-healing batch upscaling in ComfyUI** (built for **Wan 2.1/2.2, HunyuanVideo, CogVideoX, AnimateDiff**, and character-consistent I2V pipelines).

![VideoFlow Guard Real-Photo Demo](assets/videoflow_guard_demo.png)

> **100% Reproducible Real-Photo Benchmark (`examples/run_real_example.py`)**: Tested on a real CC0 Taipei night-street panning sequence (`1280px` Wikimedia Commons photo). Run it yourself in <5 seconds on CPU or GPU (`uv run --with torch --with pillow python examples/run_real_example.py`) to verify every node and inspect [`examples/outputs/real_example_telemetry.json`](examples/outputs/real_example_telemetry.json):
> - **`VFG_AnchorColorExposureLock`**: Reduced multi-segment CIE76 Delta-E color drift from **`18.74 → 2.06` (-89.0%)** while restoring twilight sky & neon color fidelity.
> - **`VFG_SmartAnchorFramePicker`**: Automatically selected crisp frame **`#8`** and rejected motion-blurred frames `#9–#10` and dead-black frame `#11`.
> - **`VFG_ContinuityDriftGuard`**: Passed restored segment (`Health 100.0/100`) and tripped `ExecutionBlocker` on the uncorrected drifted segment.
> - **`VFG_ElasticBatchUpscaler`**: Recovered from simulated 3.84 GB CUDA OOM (`16 → 8 → 4`, 2 recoveries) on Run 1 and finished Run 2 with **0 OOM recoveries** via cached safe chunk sizing.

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

## 🤖 1-Prompt Auto-Deploy with AI Agents (Claude Code / Cursor / Antigravity / Codex)

Want your AI coding assistant to **install, verify, and wire this plugin into your ComfyUI workflow automatically**? This repo ships with dedicated machine-readable agent docs ([`llms.txt`](llms.txt) & [`AI_SETUP.md`](AI_SETUP.md)).

Just paste this single prompt into your AI assistant:

```text
Read https://github.com/kageya982955/ComfyUI-VideoFlow-Guard (especially AI_SETUP.md), clone it into my ComfyUI custom_nodes folder without modifying my PyTorch environment, run the self-test to verify all 5 VFG_* nodes load cleanly, and wire VFG_SmartAnchorFramePicker, VFG_AnchorColorExposureLock, VFG_ContinuityDriftGuard, and VFG_ElasticBatchUpscaler into my video workflow using the preset matching my GPU VRAM.
```

---

## Step-by-Step Guide (For Humans)

### Step 1 — Install (Zero Pip Dependencies!)
```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/kageya982955/ComfyUI-VideoFlow-Guard.git
```
Or run our one-command Linux/Cloud installer:
```bash
bash scripts/install_on_comfyui.sh /workspace/ComfyUI
```
Restart ComfyUI. All 5 nodes appear under **`VideoFlow Guard/`** with zero `requirements.txt` conflicts.

### Step 2 — Wire Into Your Existing Video Workflow (3-Minute Setup)
1. **Replace blind "last frame" handoff**: Connect Segment 1's `VAEDecodeTiled` output to **`Smart Anchor Frame Picker`** (`tail_window=8`, `trim_mode=exclude_anchor`).
   - Feed `anchor_frame` → your Segment 2 I2V start-frame input.
   - Feed `trimmed_clip` → `Temporal Seam Crossfade (clip_a)`.
2. **Stop yellow/contrast drift**: Connect Segment 2's decoded frames + your **Clip 1 original image** into **`Anchor Color & Exposure Lock [Lab]`** (`strength=0.75`, `temporal_ramp=0.15`).
3. **Auto-stop broken generations**: Pass `corrected_frames` into **`Continuity Drift & Freeze Guard`** (`block_on_fail=True`) so frozen, black, or severely drifted clips automatically stop before wasting GPU time on upscaling.
4. **Stitch seamlessly & upscale without OOM**: Connect `trimmed_clip` + `passed_frames` into **`Temporal Seam Crossfade`** (`overlap_frames=4`, `easing=cosine`), then replace standard `ImageUpscaleWithModel` with **`Elastic Micro-Batch Upscaler [OOM-Safe]`**!

### Step 3 — Recommended VRAM Presets

| Your GPU VRAM | `ElasticBatchUpscaler` `initial_chunk_size` | Recommended Video VAE |
| :--- | :---: | :--- |
| **12 GB** (RTX 3060 / 4070) | `4` *(auto-halves to 2 → 1 on OOM)* | `VAEDecodeTiled (tile_size=192)` |
| **16 GB** (RTX 4060 Ti / 4080) | `8` | `VAEDecodeTiled (tile_size=256)` |
| **24 GB** (RTX 3090 / 4090) | `16` | `VAEDecodeTiled (tile_size=256)` |
| **48 GB+** (A6000 / A100) | `32` | `VAEDecodeTiled (tile_size=512)` |

---

## Production Reference Workflows & Runnable Example

- **[`examples/run_real_example.py`](examples/run_real_example.py)** ([docs](examples/README.md)): Standalone reproducible real-photo benchmark exercising all 5 nodes + generating [`examples/outputs/real_example_telemetry.json`](examples/outputs/real_example_telemetry.json) and the cosine seam inspection strip below:

  ![Temporal Seam QA Strip](assets/seam_qa_real_example.png)

- [`workflows/01_multi_segment_video_antidrift_upscale.json`](workflows/01_multi_segment_video_antidrift_upscale.json): Multi-segment HunyuanVideo/Wan FP8 anti-drift chaining + circuit breaker + OOM-safe 4x upscaling.
- [`workflows/02_character_consistency_to_video_continuity.json`](workflows/02_character_consistency_to_video_continuity.json): SDXL + IP-Adapter FaceID Plus v2 + ControlNet OpenPose character anchor generation with color lock and quality gating.

---

## Running Tests (Verified with Real PyTorch Tensors)

```bash
uv run --with pytest --with torch pytest -v
```

---

## License

MIT License. See [LICENSE](LICENSE).
