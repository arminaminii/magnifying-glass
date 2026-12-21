"""Layer 2.5 — PRN-DEFECT-01: Printer Head-Burnout / Vertical Streak Continuity Analysis."""
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np
from .heatmap_utils import apply_med_roi_exclusion


def _find_text_row_bands(ink_mask: np.ndarray, min_row_h: int = 8) -> List[Tuple[int, int]]:
    row_proj = np.sum(ink_mask > 0, axis=1)
    active = row_proj >= max(6, int(ink_mask.shape[1] * 0.015))
    bands: List[Tuple[int, int]] = []
    in_band = False
    start = 0
    for y, flag in enumerate(active):
        if flag and not in_band:
            start = y
            in_band = True
        elif not flag and in_band:
            if y - start >= min_row_h:
                bands.append((start, y))
            in_band = False
    if in_band and (len(active) - start) >= min_row_h:
        bands.append((start, len(active)))
    return bands


def run_printer_defect_analysis(
    image_bgr: np.ndarray,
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
    ink = (ink_bin > 0).astype(np.uint8)

    zero_map = np.zeros((wh, ww), dtype=np.float32)
    bands = _find_text_row_bands(ink, min_row_h=8)
    if len(bands) < 6:
        return {"score": 0.0, "confidence": 55.0, "evidences": [], "heatmap_norm": zero_map, "meta": {"streaks_found": 0, "rows": len(bands)}}

    row_mask = np.zeros(wh, dtype=bool)
    for y1, y2 in bands:
        row_mask[y1:y2] = True
    ink_rows = ink[row_mask, :]

    col_ink = np.mean(ink_rows, axis=0)
    kernel_nb = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1], dtype=np.float32)
    kernel_nb /= np.sum(kernel_nb)
    nb_ink = np.convolve(col_ink, kernel_nb, mode="same")

    drop_ratio = col_ink / (nb_ink + 1e-4)
    streak_cols_raw = np.where((nb_ink >= 0.09) & (drop_ratio < 0.28))[0]

    streak_groups: List[List[int]] = []
    for c in streak_cols_raw:
        if not streak_groups or c > streak_groups[-1][-1] + 2:
            streak_groups.append([int(c)])
        else:
            streak_groups[-1].append(int(c))
    streaks = [g for g in streak_groups if 1 <= len(g) <= 4]

    if len(streaks) < 2:
        return {
            "score": 0.0,
            "confidence": 58.0,
            "evidences": [],
            "heatmap_norm": zero_map,
            "meta": {"streaks_found": len(streaks), "rows": len(bands)},
        }

    row_violations: List[Tuple[Tuple[int, int], int, int, float]] = []
    for y1, y2 in bands:
        band_ink = ink[y1:y2, :]
        bridged = 0
        tested = 0
        for g in streaks:
            c0, c1 = max(0, g[0]), min(ww - 1, g[-1])
            left_x = max(0, c0 - 4)
            right_x = min(ww - 1, c1 + 4)
            has_left = np.any(band_ink[:, left_x:c0] > 0) if c0 > left_x else False
            has_right = np.any(band_ink[:, c1 + 1 : right_x + 1] > 0) if right_x > c1 else False
            if not (has_left and has_right):
                continue
            tested += 1
            center_density = float(np.mean(band_ink[:, c0 : c1 + 1]))
            nb_density = 0.5 * (
                float(np.mean(band_ink[:, left_x:c0])) + float(np.mean(band_ink[:, c1 + 1 : right_x + 1]))
            )
            if center_density >= max(0.08, 0.55 * nb_density):
                bridged += 1

        if tested >= 2:
            row_violations.append(((y1, y2), bridged, tested, bridged / float(tested)))

    if len(row_violations) < 5:
        return {
            "score": 0.0,
            "confidence": 60.0,
            "evidences": [],
            "heatmap_norm": zero_map,
            "meta": {"streaks_found": len(streaks), "rows_tested": len(row_violations)},
        }

    rates = np.array([rv[3] for rv in row_violations], dtype=np.float32)
    med_rate = float(np.median(rates))

    heatmap = np.zeros((wh, ww), dtype=np.float32)
    evidences: List[Dict[str, Any]] = []
    score = 0.0

    if med_rate <= 0.25:
        outliers = [rv for rv in row_violations if rv[3] >= 0.60 and rv[1] >= 2]
        if 1 <= len(outliers) <= max(2, int(0.35 * len(row_violations))):
            for (y1, y2), bridged, tested, vrate in outliers[:3]:
                xs = np.where(np.any(ink[y1:y2, :] > 0, axis=0))[0]
                x1 = int(xs[0]) if xs.size else 0
                x2 = int(xs[-1]) if xs.size else ww - 1
                heatmap[y1:y2, x1:x2] = np.maximum(heatmap[y1:y2, x1:x2], min(1.0, vrate))

                conf = min(91.0, round(64.0 + vrate * 25.0, 1))
                score = max(score, min(86.0, round(56.0 + vrate * 28.0, 2)))
                evidences.append({
                    "rule_code": "PRN-DEFECT-01",
                    "layer_name": "edge_sharpness",
                    "severity": "high" if vrate >= 0.75 else "medium",
                    "confidence": conf,
                    "bbox": [int(x1 * inv_scale), int(y1 * inv_scale), int(x2 * inv_scale), int(y2 * inv_scale)],
                    "role_in_graph": "target",
                    "title_fa": "قطع اثر انگشت نقص چاپگر در یک سطر متن (PRN-DEFECT-01)",
                    "description_fa": (
                        f"چاپگر این سند دارای {len(streaks)} خط سفید عمودی (نقص هد/تونر) در سرتاسر برگه است، "
                        f"اما متن این سطر روی {bridged} از {tested} خط نقص به‌طور غیرطبیعی سالم و پیوسته چاپ شده است "
                        "(نشانه جایگزینی دیجیتال متن روی قبض واقعی)."
                    ),
                    "metadata": {
                        "global_streaks": len(streaks),
                        "bridged_streaks": bridged,
                        "tested_streaks": tested,
                        "violation_rate": round(vrate, 3),
                        "median_doc_rate": round(med_rate, 3),
                    },
                })

    return {
        "score": score,
        "confidence": 82.0 if evidences else 62.0,
        "evidences": evidences,
        "heatmap_norm": heatmap,
        "meta": {
            "streaks_found": len(streaks),
            "rows_tested": len(row_violations),
            "median_violation_rate": round(med_rate, 3),
        },
    }
