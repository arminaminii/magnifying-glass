"""Layer 2 — Complete Classical Pixel Forensics Orchestrator (Phase 2 — v0.3)."""
import io
from typing import Any, Dict, List
import cv2
import numpy as np
from PIL import Image
from .cfa_resampling import run_cfa_resampling_benford
from .copy_move import run_dense_copy_move
from .edge_sharpness import build_edge_sharpness_map
from .ela import run_ela
from .heatmap_utils import encode_rgba_heatmap
from .jpeg_ghost import run_jpeg_ghost_and_grid
from .noise_analysis import run_noise_analysis
from .printer_defect import run_printer_defect_analysis
from .skew_blur import run_skew_blur_analysis
from .void_bg import run_void_bg_detection


def _decode_bgr(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is not None:
        return img
    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
        return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)


def run_l2_classical(
    raw_bytes: bytes,
    med_roi_masks: List[List[int]] = None,
    is_jpeg: bool = True,
    recompress_quality: int = 90,
    global_skew_deg: float = 0.0,
    cascade_mode: str = "full_audit",
) -> Dict[str, Any]:
    med_roi_masks = med_roi_masks or []
    img_bgr = _decode_bgr(raw_bytes)
    h, w = img_bgr.shape[:2]

    ela_res = run_ela(img_bgr, recompress_quality=recompress_quality, med_roi_masks=med_roi_masks)
    jpeg_res = run_jpeg_ghost_and_grid(img_bgr, is_jpeg=is_jpeg, med_roi_masks=med_roi_masks)
    noise_res = run_noise_analysis(img_bgr, med_roi_masks=med_roi_masks)
    cmfd_res = run_dense_copy_move(img_bgr, med_roi_masks=med_roi_masks)
    void_res = run_void_bg_detection(img_bgr, med_roi_masks=med_roi_masks)
    prn_res = run_printer_defect_analysis(img_bgr, med_roi_masks=med_roi_masks)
    skew_res = run_skew_blur_analysis(img_bgr, global_skew_deg=global_skew_deg, med_roi_masks=med_roi_masks)
    if cascade_mode == "fast_scan":
        cfa_res = {"score": 0.0, "confidence": 60.0, "evidences": [], "heatmap_norm": np.zeros((h, w), np.float32), "meta": {"skipped_in_fast_scan": True}}
    else:
        cfa_res = run_cfa_resampling_benford(img_bgr, is_jpeg=is_jpeg, med_roi_masks=med_roi_masks)
    edge_res = build_edge_sharpness_map(img_bgr, med_roi_masks=med_roi_masks)

    target_h = min(h, 600)
    target_w = max(1, int(w * (target_h / float(h))))

    def _rs(m: np.ndarray) -> np.ndarray:
        if m.shape[0] == target_h and m.shape[1] == target_w:
            return m
        return cv2.resize(m, (target_w, target_h), interpolation=cv2.INTER_AREA)

    enriched_edge = np.clip(
        0.45 * _rs(edge_res["heatmap_norm"])
        + 0.35 * _rs(skew_res["heatmap_norm"])
        + 0.25 * _rs(prn_res["heatmap_norm"]),
        0.0,
        1.0,
    )
    enriched_edge_png = encode_rgba_heatmap(enriched_edge, colormap=cv2.COLORMAP_MAGMA, alpha_floor=0.20)

    enriched_noise_res = np.maximum(_rs(noise_res["residual_norm"]), 0.85 * _rs(void_res["heatmap_norm"]))
    enriched_noise_png = encode_rgba_heatmap(enriched_noise_res, colormap=cv2.COLORMAP_OCEAN, alpha_floor=0.20)

    combined_norm = np.clip(
        np.maximum.reduce([
            0.95 * _rs(cmfd_res["heatmap_norm"]),
            0.90 * _rs(void_res["heatmap_norm"]),
            0.90 * _rs(prn_res["heatmap_norm"]),
            0.90 * _rs(skew_res["heatmap_norm"]),
            0.80 * _rs(noise_res["variance_norm"]),
            0.65 * _rs(jpeg_res["heatmap_norm"]),
            0.55 * _rs(ela_res["heatmap_norm"]),
        ]),
        0.0,
        1.0,
    )
    combined_png = encode_rgba_heatmap(combined_norm, colormap=cv2.COLORMAP_TURBO, alpha_floor=0.18)

    evidences: List[Dict[str, Any]] = []
    for mod in (cmfd_res, skew_res, prn_res, void_res, cfa_res, noise_res, jpeg_res, ela_res):
        evidences.extend(mod.get("evidences") or [])

    sub_scores = [
        cmfd_res["score"], skew_res["score"], prn_res["score"],
        void_res["score"], cfa_res["score"], noise_res["score"], jpeg_res["score"], ela_res["score"],
    ]
    active_scores = sorted([s for s in sub_scores if s > 0], reverse=True)
    if not active_scores:
        final_score = 4.0
    else:
        final_score = active_scores[0]
        for extra in active_scores[1:]:
            final_score = min(97.0, final_score + 0.16 * extra)
        final_score = round(final_score, 2)

    all_confs = [
        cmfd_res["confidence"], skew_res["confidence"], prn_res["confidence"],
        void_res["confidence"], noise_res["confidence"], jpeg_res["confidence"], ela_res["confidence"],
    ]
    confidence = round(float(np.mean(all_confs)), 2)
    if len(active_scores) >= 2:
        confidence = min(95.0, round(confidence + 12.0, 2))
    elif len(active_scores) == 1:
        confidence = min(90.0, round(confidence + 6.0, 2))

    layer_pngs = {
        "ela": ela_res["heatmap_png"],
        "jpeg_grid": jpeg_res["heatmap_png"],
        "noise_residual": enriched_noise_png,
        "noise_variance": noise_res["variance_png"],
        "copy_move": cmfd_res["heatmap_png"],
        "edge_sharpness": enriched_edge_png,
        "combined": combined_png,
    }

    return {
        "layer": "l2_classical",
        "score": final_score,
        "confidence": confidence,
        "evidences": evidences,
        "links": cmfd_res["links"],
        "layer_pngs": layer_pngs,
        "meta": {
            "version": "0.8.0", "cascade_mode": cascade_mode,
            "ela": ela_res["meta"],
            "jpeg_grid": jpeg_res["meta"],
            "noise": noise_res["meta"],
            "copy_move": cmfd_res["meta"],
            "void_bg": void_res["meta"],
            "printer_defect": prn_res["meta"],
            "skew_blur": skew_res["meta"],
            "cfa_resampling_benford": cfa_res["meta"],
        },
    }
