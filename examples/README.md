# Reproducible Real-Photo End-to-End Example

Want to verify **ComfyUI-VideoFlow-Guard** actually works on real photographic frames—not just toy synthetic blocks—in under 5 seconds on your own machine (CPU or GPU)?

## Run It Yourself

```bash
uv run --with torch --with pillow python examples/run_real_example.py
```

*(Or with your existing ComfyUI Python environment: `python3 examples/run_real_example.py`)*

## What This Script Verifies

Using a real **CC0 Public Domain** 1280px Taipei night street photograph (`sample_frames/taipei_night_anchor_cc0.jpg`, sourced from Wikimedia Commons), the script constructs a realistic 24-frame 16:9 panning sequence split across two chained video segments and injects real failure modes observed in Wan / HunyuanVideo / CogVideoX multi-segment workflows:

1. **Tail Motion Blur & Dead-Black Frame** at the end of Segment 1 (`frames #9, #10` blurred, `frame #11` dead black) → **`VFG_SmartAnchorFramePicker`** automatically rejects the bad frames and selects the sharpest handoff frame.
2. **Progressive Warm/Yellow Color Drift & Contrast Washout** across Segment 2 → **`VFG_AnchorColorExposureLock`** restores the true twilight blue sky and neon signage balance in CIE Lab space.
3. **Quality Gate Circuit-Breaking** → **`VFG_ContinuityDriftGuard`** passes the restored segment and trips `ExecutionBlocker` on the uncorrected drifted segment.
4. **Cosine Seam Stitching** → **`VFG_TemporalSeamCrossfade`** seamlessly stitches Segment 1 + Segment 2 and exports `assets/seam_qa_real_example.png`.
5. **OOM Self-Healing Micro-Batch Upscaling** → **`VFG_ElasticBatchUpscaler`** catches simulated `CUDA out of memory` exceptions (`16 → 8 → 4`), completes the full upscaled video, and runs the second segment with **0 OOM recoveries** via its learned safe-chunk cache.

All structured metrics are saved to [`outputs/real_example_telemetry.json`](outputs/real_example_telemetry.json).
