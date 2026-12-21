"""Layer 2.4 — VOID-BG-01: Dead-White Background Void Detection (Bimodal Paper-vs-Void Contrast).

Detects regions digitally erased to pure dead-white (RGB >= 253, local variance near 0)
adjacent to natural scanned/photographed paper texture. Automatically abstains on purely
digital white-background PDFs to avoid false positives.
"""
from typing import Any, Dict, List
import cv2
import numpy as np
from .heatmap_utils import apply_med_roi_exclusion, extract_hotspot_boxes


def run_void_bg_detection(
    image_bgr: np.ndarray,
    med_roi_masks: List[List[int]] = None,
) -> Dict[str, Any]:
    h, w = image_bgr.shape[:2]
    scale = min(1.0, 900.0 / max(h, w))
    work = cv2.resize(image_bgr, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else image_bgr
    wh, ww = work.shape[:2]
    inv_scale = 1.0 / scale

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY).astype(np.float32)

    ksize = (15, 15)
    loc_mean = cv2.blur(gray, ksize)
    loc_sq = cv2.blur(gray * gray, ksize)
    loc_std = np.sqrt(np.maximum(0.0, loc_sq - loc_mean * loc_mean))

    paper_mask = gray > 175.0
    total_paper = float(np.sum(paper_mask))
    zero_map = np.zeros((wh, ww), dtype=np.float32)

    if total_paper < 0.25 * wh * ww:
        return {"score": 0.0, "confidence": 55.0, "evidences": [], "heatmap_norm": zero_map, "meta": {"bimodal": False, "reason": "insufficient_paper"}}

    dead_white_mask = (gray >= 252.5) & (loc_std < 0.75)
    natural_paper_mask = paper_mask & ((gray < 248.0) | (loc_std >= 1.4))

    dead_ratio = float(np.sum(dead_white_mask)) / total_paper
    natural_ratio = float(np.sum(natural_paper_mask)) / total_paper

    if natural_ratio < 0.25 or dead_ratio < 0.004 or dead_ratio > 0.68:
        return {
            "score": 0.0,
            "confidence": 60.0,
            "evidences": [],
            "heatmap_norm": zero_map,
            "meta": {
                "bimodal": False,
                "dead_ratio": round(dead_ratio, 4),
                "natural_ratio": round(natural_ratio, 4),
            },
        }

    nat_mean = float(np.mean(gray[natural_paper_mask]))
    nat_std = float(np.median(loc_std[natural_paper_mask]))
    brightness_gap = 255.0 - nat_mean

    if brightness_gap < 5.0 and nat_std < 1.6:
        return {
            "score": 0.0,
            "confidence": 60.0,
            "evidences": [],
            "heatmap_norm": zero_map,
            "meta": {
                "bimodal": False,
                "brightness_gap": round(brightness_gap, 2),
                "natural_noise_med": round(nat_std, 3),
            },
        }

    dw_u8 = (dead_white_mask.astype(np.uint8)) * 255
    dw_u8 = cv2.morphologyEx(dw_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    dw_u8 = cv2.morphologyEx(dw_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13)))
    void_map = (dw_u8.astype(np.float32) / 255.0)
    void_map = apply_med_roi_exclusion(void_map, med_roi_masks or [], scale=scale)

    hotspots = extract_hotspot_boxes(
        void_map,
        threshold=0.5,
        min_area_ratio=0.004,
        max_area_ratio=0.65,
        max_boxes=4,
        scale_to_raw=inv_scale,
    )

    evidences: List[Dict[str, Any]] = []
    score = 0.0
    if hotspots:
        sep_strength = min(1.0, (brightness_gap / 18.0) * 0.55 + (nat_std / 4.0) * 0.45)
        score = min(84.0, round(46.0 + sep_strength * 34.0, 2))
        for idx, (box, _) in enumerate(hotspots, start=1):
            conf = min(90.0, round(62.0 + sep_strength * 26.0, 1))
            evidences.append({
                "rule_code": "VOID-BG-01",
                "layer_name": "noise_residual",
                "severity": "high" if score >= 65.0 else "medium",
                "confidence": conf,
                "bbox": box,
                "role_in_graph": "target" if idx == 1 else "standalone",
                "title_fa": "پس‌زمینه سفیدِ مُرده و فاقد بافت کاغذ (VOID-BG-01)",
                "description_fa": (
                    f"این ناحیه به‌صورت سفید مطلق (RGB≈255 و واریانس≈0) در کنار بافت طبیعی کاغذ اسکن‌شده "
                    f"(اختلاف روشنایی {brightness_gap:.1f}، نویز پایه {nat_std:.2f}) قرار دارد؛ "
                    "نشانه پاک‌کردن دیجیتال پس‌زمینه یا درج وصله سفید."
                ),
                "metadata": {
                    "brightness_gap": round(brightness_gap, 2),
                    "natural_noise_med": round(nat_std, 3),
                    "dead_ratio": round(dead_ratio, 4),
                },
            })

    return {
        "score": score,
        "confidence": 80.0 if evidences else 62.0,
        "evidences": evidences,
        "heatmap_norm": void_map,
        "meta": {
            "bimodal": bool(evidences),
            "brightness_gap": round(brightness_gap, 2),
            "natural_noise_med": round(nat_std, 3),
            "dead_ratio": round(dead_ratio, 4),
            "natural_ratio": round(natural_ratio, 4),
        },
    }
