"""Layer 3 — Deep Learning Forensic Models & AI-GLYPH-01 Orchestrator (Phase 4A — v0.5-step4a).

Supports dual deployment:
- `INFERENCE_BACKEND=triton` (production GPU with NVIDIA Triton Dynamic Batching)
- `INFERENCE_BACKEND=onnx_local` (local ONNX Runtime GPU/CPU)
- `INFERENCE_BACKEND=local_stub` (zero-GPU local dev: DL wrappers skip gracefully while AI-GLYPH-01 runs analytically)
"""
import io
from typing import Any, Dict, List
import cv2
import numpy as np
from PIL import Image
from pipeline.l2_classical.heatmap_utils import encode_rgba_heatmap
from .ai_glyph import run_ai_glyph_detector
from .backends import BaseInferenceBackend, get_inference_backend
from .wrappers import (
    run_catnet_wrapper,
    run_doctamper_adcd_wrapper,
    run_safire_wrapper,
    run_trufor_wrapper,
    run_universal_fake_detect_wrapper,
)


def _decode_bgr(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is not None:
        return img
    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
        return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)


def run_l3_deep(
    raw_bytes: bytes,
    is_jpeg: bool = True,
    med_roi_masks: List[List[int]] = None,
    backend_mode: str = "local_stub",
    triton_url: str = "localhost:8001",
    weights_dir: str = "weights",
    allow_noncommercial: bool = False,
    internally_retrained_models: List[str] = None,
    trigger_safire: bool = True,
    backend_override: BaseInferenceBackend = None,
) -> Dict[str, Any]:
    """Execute Layer 3 models with conditional routing and license enforcement."""
    med_roi_masks = med_roi_masks or []
    img_bgr = _decode_bgr(raw_bytes)
    h, w = img_bgr.shape[:2]

    backend = backend_override or get_inference_backend(
        backend_mode=backend_mode,
        triton_url=triton_url,
        weights_dir=weights_dir,
    )

    trufor_res = run_trufor_wrapper(img_bgr, backend, med_roi_masks=med_roi_masks)
    doctamper_res = run_doctamper_adcd_wrapper(img_bgr, backend, med_roi_masks=med_roi_masks)
    catnet_res = run_catnet_wrapper(
        img_bgr,
        backend,
        is_jpeg=is_jpeg,
        allow_noncommercial=allow_noncommercial,
        internally_retrained_models=internally_retrained_models,
        med_roi_masks=med_roi_masks,
    )
    safire_res = run_safire_wrapper(img_bgr, backend, trigger_safire=trigger_safire, med_roi_masks=med_roi_masks)
    ufd_res = run_universal_fake_detect_wrapper(img_bgr, backend)
    ai_glyph_res = run_ai_glyph_detector(img_bgr, backend, med_roi_masks=med_roi_masks)

    all_mods = [trufor_res, doctamper_res, catnet_res, safire_res, ufd_res, ai_glyph_res]
    evidences: List[Dict[str, Any]] = []
    for mod in all_mods:
        evidences.extend(mod.get("evidences") or [])

    # Fuse any executed pixel-level DL probability masks into a deep_mask RGBA PNG
    masks = [m["mask"] for m in all_mods if m.get("mask") is not None]
    deep_mask_png = b""
    if masks:
        fused_mask = np.clip(np.maximum.reduce(masks), 0.0, 1.0)
        deep_mask_png = encode_rgba_heatmap(fused_mask, colormap=cv2.COLORMAP_TURBO, alpha_floor=0.25)

    active_scores = sorted([float(m["score"]) for m in all_mods if float(m.get("score", 0.0)) > 0.0], reverse=True)
    if not active_scores:
        final_score = 0.0
    else:
        final_score = active_scores[0]
        for extra in active_scores[1:]:
            final_score = min(98.0, final_score + 0.16 * extra)
        final_score = round(final_score, 2)

    active_confs = [float(m["confidence"]) for m in all_mods if float(m.get("confidence", 0.0)) > 0.0]
    confidence = round(float(np.mean(active_confs)), 2) if active_confs else 60.0

    model_statuses = {m["model"]: m["status"] for m in all_mods}
    return {
        "layer": "l3_deep",
        "score": final_score,
        "confidence": confidence,
        "evidences": evidences,
        "deep_mask_png": deep_mask_png,
        "meta": {
            "version": "0.5.0-step4a",
            "backend": backend.backend_name,
            "model_statuses": model_statuses,
            "ai_glyph": ai_glyph_res.get("meta", {}),
        },
    }
