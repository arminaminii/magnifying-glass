"""Layer 4.4b — HAND-INK-01: Multi-Pen Ink Clustering in CIE Lab & YCbCr Color Spaces (100% No-OCR)."""
from typing import Any, Dict, List
import cv2
import numpy as np


def run_hand_ink_analysis(
    image_bgr: np.ndarray,
    ink_bin: np.ndarray,
    rows: List[List[Dict[str, Any]]],
    inv_scale: float = 1.0,
) -> Dict[str, Any]:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)

    evidences: List[Dict[str, Any]] = []
    score = 0.0
    rows_checked = 0

    for r_idx, row in enumerate(rows):
        if len(row) < 5:
            continue

        glyph_colors = []
        for g in row:
            x1, y1, x2, y2 = g["bbox"]
            roi_mask = ink_bin[y1:y2, x1:x2] > 0
            if int(np.sum(roi_mask)) < 10:
                continue
            eroded = cv2.erode(roi_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            use_mask = eroded if int(np.sum(eroded)) >= 6 else roi_mask

            lab_px = lab[y1:y2, x1:x2][use_mask]
            ycc_px = ycrcb[y1:y2, x1:x2][use_mask]
            L_m, a_m, b_m = np.median(lab_px, axis=0)
            _, cr_m, cb_m = np.median(ycc_px, axis=0)
            chroma = float(np.hypot(a_m - 128.0, b_m - 128.0))

            glyph_colors.append({
                "g": g,
                "L": float(L_m), "a": float(a_m), "b": float(b_m),
                "cr": float(cr_m), "cb": float(cb_m),
                "chroma": chroma,
            })

        if len(glyph_colors) < 5:
            continue
        rows_checked += 1

        if max(c["chroma"] for c in glyph_colors) < 10.5:
            continue

        L_med = float(np.median([c["L"] for c in glyph_colors]))
        a_med = float(np.median([c["a"] for c in glyph_colors]))
        b_med = float(np.median([c["b"] for c in glyph_colors]))
        cr_med = float(np.median([c["cr"] for c in glyph_colors]))
        cb_med = float(np.median([c["cb"] for c in glyph_colors]))

        d_es = []
        for c in glyph_colors:
            c["de"] = float(np.sqrt((c["L"] - L_med) ** 2 + (c["a"] - a_med) ** 2 + (c["b"] - b_med) ** 2))
            c["dab"] = float(np.hypot(c["a"] - a_med, c["b"] - b_med))
            c["dycc"] = float(np.hypot(c["cr"] - cr_med, c["cb"] - cb_med))
            d_es.append(c["de"])

        de_arr = np.array(d_es, dtype=np.float32)
        de_med = float(np.median(de_arr))
        de_mad = float(np.median(np.abs(de_arr - de_med))) + 1.5

        outliers = []
        for c in glyph_colors:
            z_de = (c["de"] - de_med) / (1.4826 * de_mad)
            if (c["dab"] >= 10.5 or c["dycc"] >= 9.5) and c["de"] >= 14.0 and z_de >= 2.8:
                outliers.append((c, z_de))

        if not (1 <= len(outliers) <= max(2, int(0.38 * len(glyph_colors)))):
            continue

        xs1 = [c["g"]["bbox"][0] for c, _ in outliers]
        ys1 = [c["g"]["bbox"][1] for c, _ in outliers]
        xs2 = [c["g"]["bbox"][2] for c, _ in outliers]
        ys2 = [c["g"]["bbox"][3] for c, _ in outliers]
        max_dab = max(c["dab"] for c, _ in outliers)
        max_de = max(c["de"] for c, _ in outliers)

        conf = min(94.0, round(68.0 + min(22.0, (max_dab - 9.0) * 1.1), 1))
        score = max(score, min(88.0, round(64.0 + min(22.0, (max_dab - 9.0) * 1.0), 2)))

        evidences.append({
            "rule_code": "HAND-INK-01",
            "layer_name": "combined",
            "severity": "high" if max_dab >= 16.0 else "medium",
            "confidence": conf,
            "bbox": [int(min(xs1) * inv_scale), int(min(ys1) * inv_scale), int(max(xs2) * inv_scale), int(max(ys2) * inv_scale)],
            "role_in_graph": "target",
            "title_fa": "تفاوت طیف رنگی جوهر در یک فیلد (احتمال اصلاح با قلم دوم)",
            "description_fa": (
                f"تعداد {len(outliers)} کاراکتر/رقم در این ردیف از نظر کرومینانس در فضای CIE Lab "
                f"(Δab={max_dab:.1f}، ΔE={max_de:.1f}) با جوهر غالب سایر ارقام همان فیلد تفاوت معنادار دارد "
                "(نشانه بازنویسی یا اصلاح رقم با خودکار دوم یا براش دیجیتال)."
            ),
            "metadata": {
                "row_index": r_idx,
                "outlier_count": len(outliers),
                "max_delta_ab": round(max_dab, 2),
                "max_delta_e": round(max_de, 2),
            },
        })

    evidences.sort(key=lambda e: e["confidence"], reverse=True)
    evidences = evidences[:4]

    return {
        "score": score,
        "confidence": 85.0 if evidences else 62.0,
        "evidences": evidences,
        "meta": {"rows_checked": rows_checked, "ink_anomalies": len(evidences)},
    }
