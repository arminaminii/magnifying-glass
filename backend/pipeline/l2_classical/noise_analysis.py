"""Layer 2.2 — Wavelet Noise Residual, Local Noise Variance & Noisesniffer-Style Anomaly Detection."""
from typing import Any, Dict, List
import cv2
import numpy as np
from .heatmap_utils import apply_med_roi_exclusion, encode_rgba_heatmap, extract_hotspot_boxes, normalize_map


def _haar_hh_residual(gray: np.ndarray) -> np.ndarray:
    try:
        import pywt  # type: ignore
        _, (_, _, hh) = pywt.dwt2(gray.astype(np.float32), "db2")
        return cv2.resize(np.abs(hh).astype(np.float32), (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    except Exception:
        h, w = gray.shape[:2]
        h2, w2 = (h // 2) * 2, (w // 2) * 2
        g = gray[:h2, :w2].astype(np.float32)
        hh = 0.5 * (g[0::2, 0::2] - g[0::2, 1::2] - g[1::2, 0::2] + g[1::2, 1::2])
        return cv2.resize(np.abs(hh), (w, h), interpolation=cv2.INTER_LINEAR)


def run_noise_analysis(
    image_bgr: np.ndarray,
    med_roi_masks: List[List[int]] = None,
) -> Dict[str, Any]:
    h, w = image_bgr.shape[:2]
    scale = min(1.0, 1000.0 / max(h, w))
    work = cv2.resize(image_bgr, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else image_bgr
    inv_scale = 1.0 / scale

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

    hh_res = _haar_hh_residual(gray)
    med_res = np.abs(gray.astype(np.float32) - cv2.medianBlur(gray, 3).astype(np.float32))
    residual = 0.55 * hh_res + 0.45 * med_res

    paper_med = float(np.median(gray))
    ink_thresh = min(135.0, max(50.0, paper_med - 65.0))
    ink_bin = (gray < ink_thresh).astype(np.uint8) * 255
    ink_halo = cv2.dilate(ink_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    bg_valid = ~ink_halo

    bg_vals = residual[bg_valid]
    bg_med_res = float(np.median(bg_vals)) if bg_vals.size > 100 else 0.0
    bg_residual = np.where(bg_valid, residual, bg_med_res).astype(np.float32)

    ksize = (25, 25)
    local_mean = cv2.blur(bg_residual, ksize)
    local_sq = cv2.blur(bg_residual * bg_residual, ksize)
    local_std = np.sqrt(np.maximum(0.0, local_sq - local_mean * local_mean))

    res_masked = apply_med_roi_exclusion(bg_residual, med_roi_masks or [], scale=scale)
    std_masked = apply_med_roi_exclusion(local_std, med_roi_masks or [], scale=scale)

    valid_stds = std_masked[bg_valid]
    med_noise = float(np.median(valid_stds)) if valid_stds.size >= 150 else 0.0
    mad_noise = float(np.median(np.abs(valid_stds - med_noise))) + 0.08 if valid_stds.size >= 150 else 0.5

    high_noise_z = np.clip((std_masked - med_noise) / (1.4826 * mad_noise + 0.25), 0.0, 15.0)
    too_clean_map = np.zeros_like(std_masked)
    if med_noise >= 1.1:
        too_clean_map = np.where(std_masked < 0.20 * med_noise, 1.0 - (std_masked / (0.20 * med_noise + 1e-4)), 0.0)
        too_clean_map = apply_med_roi_exclusion(too_clean_map, med_roi_masks or [], scale=scale)

    residual_norm = normalize_map(res_masked, low_pct=15.0, high_pct=99.0)
    variance_anomaly = np.maximum(normalize_map(high_noise_z, low_pct=40.0, high_pct=99.5), too_clean_map)

    evidences: List[Dict[str, Any]] = []
    score = 0.0

    peak_high_z = float(np.percentile(high_noise_z, 99.6)) if high_noise_z.size else 0.0
    if peak_high_z >= 6.0:
        high_boxes = extract_hotspot_boxes(
            normalize_map(high_noise_z, low_pct=40.0, high_pct=99.6),
            threshold=0.76,
            min_area_ratio=0.002,
            max_boxes=3,
            scale_to_raw=inv_scale,
        )
        if high_boxes:
            score = max(score, min(80.0, round(36.0 + (peak_high_z - 5.5) * 7.5, 2)))
            for box, peak in high_boxes:
                evidences.append({
                    "rule_code": "NOISE-SPLICE-01",
                    "layer_name": "noise_variance",
                    "severity": "high" if peak_high_z >= 7.5 else "medium",
                    "confidence": min(88.0, round(58.0 + peak * 26.0, 1)),
                    "bbox": box,
                    "role_in_graph": "standalone",
                    "title_fa": "ناهماهنگی الگوی نویز حسگر (احتمال Splicing)",
                    "description_fa": (
                        f"شدت و بافت نویز پس‌زمینه در این ناحیه با نویز طبیعی بقیه سند تفاوت شدید دارد "
                        f"(Noise Z={peak_high_z:.1f})؛ احتمال چسباندن قطعه از منبع دیگر."
                    ),
                    "metadata": {"peak_high_z": round(peak_high_z, 2), "page_median_noise": round(med_noise, 3)},
                })

    clean_ratio = float(np.mean(too_clean_map > 0.72))
    if med_noise >= 1.1 and 0.004 <= clean_ratio <= 0.45:
        clean_boxes = extract_hotspot_boxes(
            too_clean_map,
            threshold=0.72,
            min_area_ratio=0.003,
            max_area_ratio=0.38,
            max_boxes=3,
            scale_to_raw=inv_scale,
        )
        if clean_boxes:
            score = max(score, min(80.0, round(44.0 + min(32.0, med_noise * 12.0), 2)))
            for box, peak in clean_boxes:
                evidences.append({
                    "rule_code": "NOISE-TOO-CLEAN-01",
                    "layer_name": "noise_residual",
                    "severity": "high",
                    "confidence": min(86.0, round(60.0 + peak * 24.0, 1)),
                    "bbox": box,
                    "role_in_graph": "standalone",
                    "title_fa": "ناحیه بیش‌ازحد تمیز و فاقد نویز طبیعی کاغذ",
                    "description_fa": "نویز طبیعی حسگر/اسکنر در این ناحیه به‌طور غیرعادی ناپدید شده است (رایج در وصله سفید یا پاک‌کردن دیجیتال).",
                    "metadata": {"page_median_noise": round(med_noise, 3), "clean_area_ratio": round(clean_ratio, 4)},
                })

    res_png = encode_rgba_heatmap(residual_norm, colormap=cv2.COLORMAP_OCEAN, alpha_floor=0.20)
    var_png = encode_rgba_heatmap(variance_anomaly, colormap=cv2.COLORMAP_TURBO, alpha_floor=0.22)

    return {
        "score": score,
        "confidence": 74.0 if evidences else 62.0,
        "evidences": evidences,
        "residual_norm": residual_norm,
        "variance_norm": variance_anomaly,
        "residual_png": res_png,
        "variance_png": var_png,
        "meta": {
            "page_median_noise": round(med_noise, 3),
            "peak_high_z": round(peak_high_z, 2),
            "clean_area_ratio": round(clean_ratio, 4),
        },
    }
