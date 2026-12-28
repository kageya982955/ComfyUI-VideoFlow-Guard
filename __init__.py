"""
ComfyUI-VideoFlow-Guard
Zero-dependency PyTorch custom node suite for long-video multi-segment continuity
and OOM self-healing batch execution in ComfyUI (Wan, HunyuanVideo, CogVideoX, AnimateDiff).

Nodes:
1. SmartAnchorFramePicker  - Picks the sharpest, motion-stable anchor frame from a clip tail & trims cleanly.
2. AnchorColorExposureLock - Locks segment color/luminance back to Clip 1 anchor in CIE Lab space (anti-drift).
3. ContinuityDriftGuard    - Detects color drift, frozen motion, flicker, and NaN/black frames; short-circuits via ExecutionBlocker.
4. TemporalSeamCrossfade   - Cosine-eased overlap stitching with visual seam inspection strip.
5. ElasticBatchUpscaler    - Self-healing micro-batch model upscaler that catches OOM, halves chunk size, caches safe size, and finishes cleanly.
"""

if __package__:
    from .nodes.anchor_picker import SmartAnchorFramePicker
    from .nodes.color_lock import AnchorColorExposureLock
    from .nodes.drift_guard import ContinuityDriftGuard
    from .nodes.elastic_upscaler import ElasticBatchUpscaler
    from .nodes.seam_blender import TemporalSeamCrossfade
else:
    from nodes.anchor_picker import SmartAnchorFramePicker
    from nodes.color_lock import AnchorColorExposureLock
    from nodes.drift_guard import ContinuityDriftGuard
    from nodes.elastic_upscaler import ElasticBatchUpscaler
    from nodes.seam_blender import TemporalSeamCrossfade

NODE_CLASS_MAPPINGS = {
    "VFG_SmartAnchorFramePicker": SmartAnchorFramePicker,
    "VFG_AnchorColorExposureLock": AnchorColorExposureLock,
    "VFG_ContinuityDriftGuard": ContinuityDriftGuard,
    "VFG_TemporalSeamCrossfade": TemporalSeamCrossfade,
    "VFG_ElasticBatchUpscaler": ElasticBatchUpscaler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VFG_SmartAnchorFramePicker": "Smart Anchor Frame Picker (VideoFlow Guard)",
    "VFG_AnchorColorExposureLock": "Anchor Color & Exposure Lock [Lab] (VideoFlow Guard)",
    "VFG_ContinuityDriftGuard": "Continuity Drift & Freeze Guard (VideoFlow Guard)",
    "VFG_TemporalSeamCrossfade": "Temporal Seam Crossfade & QA Strip (VideoFlow Guard)",
    "VFG_ElasticBatchUpscaler": "Elastic Micro-Batch Upscaler [OOM-Safe] (VideoFlow Guard)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
