"""Layer 2.1a — Error Level Analysis (ELA) with localized z-score anomaly scoring."""
from typing import Any, Dict, List
import cv2
import numpy as np
from .heatmap_utils import apply_med_roi_exclusion, encode_rgba_heatmap, extract_hotspot_boxes, normalize_map


def run_ela(
    image_bgr: np.ndarray,
    recompress_quality: int = 90,
    med_roi_masks: List[List[int]] = None,
) -> Dict[str, Any]:
    """Recompress image at `recompress_quality` and detect localized ELA spikes."""
    h, w = image_bgr.shape[:2]
    ok, enc = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(recompress_quality)])
    if not ok:
        return {"score": 0.0, "confidence": 40.0, "evidences": [], "heatmap_norm": np.zeros((h, w), np.float32), "heatmap_png": b"", "meta": {}}

    recomp = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    diff = np.abs(image_bgr.astype(np.float32) - recomp.astype(np.float32))
    ela_raw = np.mean(diff, axis=2)

    # Smooth over 8x8 blocks to suppress isolated text-edge ringing and highlight spliced patches
    ela_smooth = cv2.GaussianBlur(ela_raw, (15, 15), 0)
    ela_masked = apply_med_roi_exclusion(ela_smooth, med_roi_masks or [], scale=1.0)

    # Robust z-score relative to page median/MAD
    nonzero = ela_masked[ela_masked > 0]
    med = float(np.median(nonzero)) if nonzero.size else 0.0
    mad = float(np.median(np.abs(nonzero - med))) + 1e-4 if nonzero.size else 1.0
    z_map = np.clip((ela_masked - med) / (1.4826 * mad + 0.5), 0.0, 12.0)

    norm_map = normalize_map(z_map, low_pct=40.0, high_pct=99.5)
    hotspots = extract_hotspot_boxes(norm_map, threshold=0.72, min_area_ratio=0.0012, max_boxes=4)

    # Compute overall ELA anomaly score (capped conservatively since ELA alone has FP risk)
    peak_z = float(np.percentile(z_map, 99.6)) if z_map.size else 0.0
    score = 0.0
    evidences: List[Dict[str, Any]] = []
    if peak_z >= 4.2 and hotspots:
        score = min(68.0, round(22.0 + (peak_z - 3.5) * 9.0, 2))
        for box, peak in hotspots:
            ev_conf = min(82.0, round(52.0 + peak * 28.0, 1))
            evidences.append({
                "rule_code": "ELA-ANOMALY-01",
                "layer_name": "ela",
                "severity": "medium" if peak_z < 6.0 else "high",
                "confidence": ev_conf,
                "bbox": box,
                "role_in_graph": "standalone",
                "title_fa": "ناهمگونی سطح خطای فشرده‌سازی (ELA)",
                "description_fa": (
                    f"در این ناحیه نرخ خطای فشرده‌سازی مجدد JPEG نسبت به کل سند اختلاف معنادار دارد "
                    f"(Z-score={peak_z:.1f})؛ احتمال درج یا ویرایش محلی."
                ),
                "metadata": {"peak_z": round(peak_z, 2), "recompress_q": recompress_quality},
            })

    heatmap_png = encode_rgba_heatmap(norm_map, colormap=cv2.COLORMAP_INFERNO, alpha_floor=0.22)
    return {
        "score": score,
        "confidence": 62.0 if evidences else 55.0,
        "evidences": evidences,
        "heatmap_norm": norm_map,
        "heatmap_png": heatmap_png,
        "meta": {"recompress_quality": recompress_quality, "median_ela": round(med, 3), "peak_z": round(peak_z, 2)},
    }
