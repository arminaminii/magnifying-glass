"""Layer 2.6 — SKEW-BLUR-01: Global vs Local Skew Angle & Edge Sharpness (Blur/ESF) Mismatch."""
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np
from .heatmap_utils import apply_med_roi_exclusion


def _estimate_band_skew(band_bin: np.ndarray, angle_range: float = 5.0, step: float = 0.25) -> float:
    h, w = band_bin.shape[:2]
    if h < 12 or w < 40 or np.sum(band_bin > 0) < 40:
        return 0.0
    center = (w / 2.0, h / 2.0)
    best_angle = 0.0
    best_var = -1.0
    for ang in np.arange(-angle_range, angle_range + 1e-6, step):
        M = cv2.getRotationMatrix2D(center, float(ang), 1.0)
        rot = cv2.warpAffine(band_bin, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        v = float(np.var(np.sum(rot > 0, axis=1).astype(np.float32)))
        if v > best_var:
            best_var = v
            best_angle = float(ang)
    return round(best_angle, 2)


def _measure_band_sharpness(band_gray: np.ndarray, band_bin: np.ndarray) -> Dict[str, float]:
    edge_zone = cv2.dilate(band_bin, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))) > 0
    if int(np.sum(edge_zone)) < 40:
        return {"lap_energy": 0.0, "grad_steepness": 0.0, "contrast": 0.0}

    f = band_gray.astype(np.float32)
    p5 = float(np.percentile(f[edge_zone], 5))
    p95 = float(np.percentile(f[edge_zone], 95))
    contrast = max(15.0, p95 - p5)
    norm_f = (f - p5) / contrast

    lap = np.abs(cv2.Laplacian(norm_f, cv2.CV_32F, ksize=3))
    gx = cv2.Sobel(norm_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm_f, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)

    return {
        "lap_energy": round(float(np.percentile(lap[edge_zone], 90)), 4),
        "grad_steepness": round(float(np.percentile(grad[edge_zone], 90)), 4),
        "contrast": round(contrast, 2),
    }


def _segment_content_bands(ink_bin: np.ndarray) -> List[Tuple[int, int, int, int]]:
    h, w = ink_bin.shape[:2]
    row_proj = np.sum(ink_bin > 0, axis=1)
    active = row_proj >= max(8, int(w * 0.012))

    raw_bands: List[Tuple[int, int]] = []
    in_b = False
    start = 0
    gap_tol = max(6, int(h * 0.012))
    gap_count = 0
    for y, flag in enumerate(active):
        if flag:
            if not in_b:
                start = y
                in_b = True
            gap_count = 0
        elif in_b:
            gap_count += 1
            if gap_count > gap_tol:
                end = y - gap_count
                if end - start >= 12:
                    raw_bands.append((start, end))
                in_b = False
    if in_b and (h - start) >= 12:
        raw_bands.append((start, h))

    boxes: List[Tuple[int, int, int, int]] = []
    for y1, y2 in raw_bands:
        xs = np.where(np.any(ink_bin[y1:y2, :] > 0, axis=0))[0]
        if xs.size < 20:
            continue
        x1, x2 = int(xs[0]), int(xs[-1])
        if (x2 - x1) >= max(50, int(w * 0.12)):
            boxes.append((x1, y1, x2, y2))
    return boxes


def run_skew_blur_analysis(
    image_bgr: np.ndarray,
    global_skew_deg: float = 0.0,
    med_roi_masks: List[List[int]] = None,
) -> Dict[str, Any]:
    h, w = image_bgr.shape[:2]
    scale = min(1.0, 1000.0 / max(h, w))
    work = cv2.resize(image_bgr, (max(64, int(w * scale)), max(64, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else image_bgr
    wh, ww = work.shape[:2]
    inv_scale = 1.0 / scale

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    _, ink_bin = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_bin = apply_med_roi_exclusion(ink_bin, med_roi_masks or [], scale=scale)

    zero_map = np.zeros((wh, ww), dtype=np.float32)
    bands = _segment_content_bands(ink_bin)
    if len(bands) < 2:
        return {"score": 0.0, "confidence": 55.0, "evidences": [], "heatmap_norm": zero_map, "meta": {"bands": len(bands)}}

    band_stats: List[Dict[str, Any]] = []
    for (x1, y1, x2, y2) in bands:
        pad = 4
        ry1, ry2 = max(0, y1 - pad), min(wh, y2 + pad)
        rx1, rx2 = max(0, x1 - pad), min(ww, x2 + pad)
        b_gray = gray[ry1:ry2, rx1:rx2]
        b_bin = ink_bin[ry1:ry2, rx1:rx2]
        band_stats.append({
            "bbox_work": [rx1, ry1, rx2, ry2],
            "bbox_raw": [int(rx1 * inv_scale), int(ry1 * inv_scale), int(rx2 * inv_scale), int(ry2 * inv_scale)],
            "skew_deg": _estimate_band_skew(b_bin),
            **_measure_band_sharpness(b_gray, b_bin),
        })

    laps = np.array([b["lap_energy"] for b in band_stats if b["lap_energy"] > 0], dtype=np.float32)
    grads = np.array([b["grad_steepness"] for b in band_stats if b["grad_steepness"] > 0], dtype=np.float32)
    if laps.size < 2:
        return {"score": 0.0, "confidence": 55.0, "evidences": [], "heatmap_norm": zero_map, "meta": {"bands": len(band_stats)}}

    min_lap, max_lap = float(np.min(laps)), float(np.max(laps))
    min_grad, max_grad = float(np.min(grads)), float(np.max(grads))
    skews = [b["skew_deg"] for b in band_stats]
    ref_skew = band_stats[0]["skew_deg"] if abs(band_stats[0]["skew_deg"]) >= abs(global_skew_deg) else global_skew_deg

    heatmap = np.zeros((wh, ww), dtype=np.float32)
    evidences: List[Dict[str, Any]] = []
    score = 0.0

    for b in band_stats:
        skew_diff = abs(b["skew_deg"] - ref_skew)
        lap_ratio = b["lap_energy"] / (min_lap + 1e-4)
        grad_ratio = b["grad_steepness"] / (min_grad + 1e-4)

        has_skew_mismatch = skew_diff >= 1.15
        has_blur_mismatch = (lap_ratio >= 1.85 and grad_ratio >= 1.45)

        if has_skew_mismatch and has_blur_mismatch:
            rx1, ry1, rx2, ry2 = b["bbox_work"]
            heatmap[ry1:ry2, rx1:rx2] = 0.95
            score = max(score, 88.0)
            evidences.append({
                "rule_code": "SKEW-BLUR-01",
                "layer_name": "edge_sharpness",
                "severity": "critical",
                "confidence": 91.0,
                "bbox": b["bbox_raw"],
                "role_in_graph": "target",
                "title_fa": "تضاد هم‌زمان زاویه و تیزی لبه (متن دیجیتال روی اسکن کج)",
                "description_fa": (
                    f"این بخش از متن هم از نظر زاویه ({b['skew_deg']}° در برابر مرجع {ref_skew}°) "
                    f"و هم از نظر تیزی لبه/تاری (نسبت Laplacian={lap_ratio:.2f}x) با سربرگ/بخش‌های اسکن‌شده "
                    "تفاوت شدید دارد؛ نشانه بسیار قوی تایپ دیجیتال روی سربرگ اسکن‌شده."
                ),
                "metadata": {
                    "band_skew_deg": b["skew_deg"],
                    "ref_skew_deg": ref_skew,
                    "skew_diff_deg": round(skew_diff, 2),
                    "lap_ratio": round(lap_ratio, 2),
                    "grad_ratio": round(grad_ratio, 2),
                },
            })
        elif has_blur_mismatch and lap_ratio >= 2.20:
            rx1, ry1, rx2, ry2 = b["bbox_work"]
            heatmap[ry1:ry2, rx1:rx2] = np.maximum(heatmap[ry1:ry2, rx1:rx2], 0.78)
            score = max(score, 74.0)
            evidences.append({
                "rule_code": "SKEW-BLUR-01",
                "layer_name": "edge_sharpness",
                "severity": "high",
                "confidence": 82.0,
                "bbox": b["bbox_raw"],
                "role_in_graph": "target",
                "title_fa": "تضاد شدید کرنل تاری / وضوح دیجیتال با اسکن (Blur Mismatch)",
                "description_fa": f"وضوح لبه‌های متن در این ناحیه {lap_ratio:.2f} برابر تیزتر از سایر بخش‌های سند است.",
                "metadata": {"lap_ratio": round(lap_ratio, 2), "grad_ratio": round(grad_ratio, 2)},
            })
        elif has_skew_mismatch and skew_diff >= 1.60:
            rx1, ry1, rx2, ry2 = b["bbox_work"]
            heatmap[ry1:ry2, rx1:rx2] = np.maximum(heatmap[ry1:ry2, rx1:rx2], 0.70)
            score = max(score, 66.0)
            evidences.append({
                "rule_code": "SKEW-BLUR-01",
                "layer_name": "edge_sharpness",
                "severity": "high",
                "confidence": 78.0,
                "bbox": b["bbox_raw"],
                "role_in_graph": "target",
                "title_fa": "ناهم‌ترازی زاویه محلی متن با زاویه سراسری سند (Skew Mismatch)",
                "description_fa": f"زاویه این ردیف متن ({b['skew_deg']}°) با زاویه مرجع سند ({ref_skew}°) اختلاف {skew_diff:.2f} درجه دارد.",
                "metadata": {"band_skew_deg": b["skew_deg"], "ref_skew_deg": ref_skew, "skew_diff_deg": round(skew_diff, 2)},
            })

    return {
        "score": score,
        "confidence": 85.0 if evidences else 62.0,
        "evidences": evidences,
        "heatmap_norm": heatmap,
        "meta": {
            "bands_analyzed": len(band_stats),
            "ref_skew_deg": ref_skew,
            "skew_spread_deg": round(max(skews) - min(skews), 2) if skews else 0.0,
            "lap_max_min_ratio": round(max_lap / (min_lap + 1e-4), 2),
            "grad_max_min_ratio": round(max_grad / (min_grad + 1e-4), 2),
        },
    }
