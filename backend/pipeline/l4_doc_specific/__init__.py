"""Layer 4 — Complete Document-Specific Forensics Orchestrator (100% No-OCR Core — Phase 3 v0.4)."""
import io
from typing import Any, Dict, List
import cv2
import numpy as np
from PIL import Image
from .dig_copy import run_dig_copy
from .dotline import run_dotline_analysis
from .glyph_consistency import run_glyph_consistency
from .glyph_utils import compute_ink_mask, extract_glyphs, group_glyphs_into_rows
from .hand_ink import run_hand_ink_analysis
from .row_pair import run_row_pair_analysis
from .sign_stamp import run_sign_stamp_analysis


def _decode_bgr(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is not None:
        return img
    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
        return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)


def run_l4_doc_specific(
    raw_bytes: bytes,
    med_roi_masks: List[List[int]] = None,
) -> Dict[str, Any]:
    med_roi_masks = med_roi_masks or []
    img_bgr = _decode_bgr(raw_bytes)
    h, w = img_bgr.shape[:2]

    scale = min(1.0, 1200.0 / max(h, w))
    work = cv2.resize(img_bgr, (max(64, int(w * scale)), max(64, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else img_bgr
    inv_scale = 1.0 / scale

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)
    hp_residual = gray_f - cv2.GaussianBlur(gray_f, (9, 9), 2.0)

    p5, p95 = float(np.percentile(gray_f, 5)), float(np.percentile(gray_f, 95))
    norm_g = (gray_f - p5) / max(15.0, p95 - p5)
    lap_norm = np.abs(cv2.Laplacian(norm_g, cv2.CV_32F, ksize=3))

    ink_bin = compute_ink_mask(gray, med_roi_masks=med_roi_masks, scale=scale)
    glyphs = extract_glyphs(gray, ink_bin, hp_residual, lap_norm)
    rows = group_glyphs_into_rows(glyphs)

    dig_res = run_dig_copy(gray, ink_bin, glyphs, rows, inv_scale=inv_scale)
    gly_res = run_glyph_consistency(rows, inv_scale=inv_scale, ink_bin=ink_bin)
    row_res = run_row_pair_analysis(rows, inv_scale=inv_scale)
    dot_res = run_dotline_analysis(gray, ink_bin, inv_scale=inv_scale)
    ink_res = run_hand_ink_analysis(work, ink_bin, rows, inv_scale=inv_scale)
    sig_res = run_sign_stamp_analysis(
        work, gray, ink_bin, glyphs, med_roi_masks=med_roi_masks, scale=scale, inv_scale=inv_scale
    )

    evidences: List[Dict[str, Any]] = []
    for mod in (dig_res, sig_res, dot_res, ink_res, row_res, gly_res):
        evidences.extend(mod.get("evidences") or [])

    sub_scores = [
        dig_res["score"], sig_res["score"], dot_res["score"],
        ink_res["score"], row_res["score"], gly_res["score"],
    ]
    active = sorted([s for s in sub_scores if s > 0], reverse=True)
    if not active:
        final_score = 0.0
    else:
        final_score = active[0]
        for extra in active[1:]:
            final_score = min(97.0, final_score + 0.16 * extra)
        final_score = round(final_score, 2)

    all_confs = [
        dig_res["confidence"], sig_res["confidence"], dot_res["confidence"],
        ink_res["confidence"], row_res["confidence"], gly_res["confidence"],
    ]
    confidence = round(float(np.mean(all_confs)), 2)
    if len(active) >= 2:
        confidence = min(95.0, round(confidence + 12.0, 2))
    elif len(active) == 1:
        confidence = min(90.0, round(confidence + 6.0, 2))

    return {
        "layer": "l4_doc_specific",
        "score": final_score,
        "confidence": confidence,
        "evidences": evidences,
        "links": dig_res["links"],
        "meta": {
            "version": "0.4.0-phase3",
            "glyphs_extracted": len(glyphs),
            "rows_grouped": len(rows),
            "dig_copy": dig_res["meta"],
            "glyph_consistency": gly_res["meta"],
            "row_pair": row_res["meta"],
            "dotline": dot_res["meta"],
            "hand_ink": ink_res["meta"],
            "sign_stamp": sig_res["meta"],
        },
    }
