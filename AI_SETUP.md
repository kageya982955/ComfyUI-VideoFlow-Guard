# ComfyUI-VideoFlow-Guard — AI Agent Auto-Deployment & Wiring Spec

> This document is written for AI coding agents (Antigravity, Claude Code, Cursor, Codex, Gemini CLI) so you can **automatically install, verify, and wire `ComfyUI-VideoFlow-Guard` into a user's ComfyUI environment** without human intervention.

---

## 1. Zero-Dependency Guarantee
- **No `pip install` required.** Do NOT run `pip install` or modify the user's PyTorch/CUDA packages.
- Only relies on `torch` and Python standard library already present in every ComfyUI environment.

---

## 2. Automated Installation & Verification Steps

### Step A: Locate ComfyUI Directory
Check common paths (or ask user if none exist):
- `/workspace/ComfyUI` (RunPod / Vast.ai / Cloud Linux)
- `~/ComfyUI`
- `./ComfyUI`

### Step B: Clone into `custom_nodes/`
```bash
COMFY_DIR="/path/to/ComfyUI"
git clone https://github.com/kageya982955/ComfyUI-VideoFlow-Guard.git "${COMFY_DIR}/custom_nodes/ComfyUI-VideoFlow-Guard"
```

### Step C: Verify Package Integrity (Safe Offline/Online Self-Test)
```bash
python3 -c "import sys; sys.path.insert(0, '${COMFY_DIR}/custom_nodes/ComfyUI-VideoFlow-Guard'); import __init__ as vfg; print(list(vfg.NODE_CLASS_MAPPINGS.keys()))"
```
Expected output:
```text
['VFG_SmartAnchorFramePicker', 'VFG_AnchorColorExposureLock', 'VFG_ContinuityDriftGuard', 'VFG_TemporalSeamCrossfade', 'VFG_ElasticBatchUpscaler']
```
Optional full PyTorch test suite (if `pytest` is installed):
```bash
pytest "${COMFY_DIR}/custom_nodes/ComfyUI-VideoFlow-Guard/tests" -v
```

### Step D: Restart ComfyUI
Restart the running ComfyUI process so the newly registered nodes appear under **`VideoFlow Guard/`**.

---

## 3. Exact Node Class Names & Slot Indices (For Programmatic Workflow JSON Wiring)

When editing a user's ComfyUI API JSON workflow, use these exact `class_type` keys and 0-based output slot indices:

### 1) `VFG_SmartAnchorFramePicker`
- **Inputs (required):**
  - `frames`: `IMAGE` (decoded video frames from Segment 1)
  - `tail_window`: `INT` (default `8`; scan last K frames)
  - `sharpness_weight`: `FLOAT` (default `0.65`)
  - `stability_weight`: `FLOAT` (default `0.25`)
  - `recency_weight`: `FLOAT` (default `0.10`)
  - `trim_mode`: `"exclude_anchor"` | `"include_anchor"` (use `"exclude_anchor"` when feeding `anchor_frame` as Frame 0 of Segment 2)
- **Outputs (by index):**
  - `[0]` `anchor_frame` (`IMAGE`, shape `(1, H, W, C)`) -> wire to Segment 2 I2V start-image input
  - `[1]` `trimmed_clip` (`IMAGE`) -> wire to `VFG_TemporalSeamCrossfade.clip_a`
  - `[2]` `anchor_index` (`INT`)
  - `[3]` `debug_strip` (`IMAGE`) -> optional `PreviewImage`
  - `[4]` `report_json` (`STRING`)

### 2) `VFG_AnchorColorExposureLock`
- **Inputs (required):**
  - `frames`: `IMAGE` (Segment N decoded frames)
  - `anchor_reference`: `IMAGE` (original Clip 1 reference image or first frame)
  - `strength`: `FLOAT` (default `0.75`; chroma lock in CIE Lab)
  - `luminance_weight`: `FLOAT` (default `0.65`; exposure lock)
  - `temporal_ramp`: `FLOAT` (default `0.15`; stronger correction toward later frames)
- **Outputs (by index):**
  - `[0]` `corrected_frames` (`IMAGE`) -> wire to `VFG_ContinuityDriftGuard.frames`
  - `[1]` `delta_e_before` (`FLOAT`)
  - `[2]` `delta_e_after` (`FLOAT`)
  - `[3]` `drift_report_json` (`STRING`)

### 3) `VFG_ContinuityDriftGuard`
- **Inputs (required):**
  - `frames`: `IMAGE`
  - `max_delta_e`: `FLOAT` (default `18.0`)
  - `min_motion_delta`: `FLOAT` (default `0.002`; catches static frozen video)
  - `max_flicker_jump`: `FLOAT` (default `0.22`; catches luminance spikes)
  - `max_corrupt_ratio`: `FLOAT` (default `0.05`; catches NaN / black frames)
  - `block_on_fail`: `BOOLEAN` (default `true`; emits native `ExecutionBlocker`)
- **Inputs (optional):**
  - `anchor_reference`: `IMAGE`
- **Outputs (by index):**
  - `[0]` `passed_frames` (`IMAGE` or `ExecutionBlocker`) -> wire to `VFG_TemporalSeamCrossfade.clip_b` or upscaler
  - `[1]` `is_passed` (`BOOLEAN`)
  - `[2]` `health_score` (`FLOAT`, 0–100)
  - `[3]` `qa_report_json` (`STRING`)

### 4) `VFG_TemporalSeamCrossfade`
- **Inputs (required):**
  - `clip_a`: `IMAGE`
  - `clip_b`: `IMAGE`
  - `overlap_frames`: `INT` (default `4`)
  - `easing`: `"cosine"` | `"linear"`
  - `match_seam_exposure`: `BOOLEAN` (default `true`)
- **Outputs (by index):**
  - `[0]` `stitched_frames` (`IMAGE`) -> wire to `VFG_ElasticBatchUpscaler.images` or video saver
  - `[1]` `seam_qa_strip` (`IMAGE`) -> optional `PreviewImage`
  - `[2]` `total_frames` (`INT`)
  - `[3]` `seam_report_json` (`STRING`)

### 5) `VFG_ElasticBatchUpscaler`
- **Inputs (required):**
  - `upscale_model`: `UPSCALE_MODEL` (from `UpscaleModelLoader`)
  - `images`: `IMAGE` (video frames batch)
  - `initial_chunk_size`: `INT` (recommended: `8` for 12GB VRAM, `16` for 24GB VRAM, `32` for 48GB+ VRAM)
  - `remember_safe_chunk`: `BOOLEAN` (default `true`)
  - `unload_model_after`: `BOOLEAN` (default `true`)
- **Outputs (by index):**
  - `[0]` `upscaled_images` (`IMAGE`)
  - `[1]` `learned_chunk_size` (`INT`)
  - `[2]` `oom_recoveries` (`INT`)
  - `[3]` `telemetry_json` (`STRING`)

---

## 4. Recommended Presets by GPU VRAM

| GPU VRAM | `VFG_ElasticBatchUpscaler.initial_chunk_size` | Video VAE Decode | `VFG_AnchorColorExposureLock` |
| :--- | :---: | :--- | :--- |
| **12 GB (RTX 3060 / 4070)** | `4` (auto-halves to `2` or `1` if needed) | `VAEDecodeTiled` (`tile_size=192`) | `strength=0.75, temporal_ramp=0.15` |
| **16 GB (RTX 4060 Ti / 4080)** | `8` | `VAEDecodeTiled` (`tile_size=256`) | `strength=0.75, temporal_ramp=0.15` |
| **24 GB (RTX 3090 / 4090)** | `16` | `VAEDecodeTiled` (`tile_size=256`) | `strength=0.75, temporal_ramp=0.15` |
| **48 GB+ (A6000 / A100)** | `32` | Standard or `VAEDecodeTiled` (`512`) | `strength=0.70, temporal_ramp=0.10` |
