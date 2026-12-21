"""Layer 4.4a — DOTLINE-01: Printed Dotted-Line Continuity & Erasure Detection (100% No-OCR)."""
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np


def run_dotline_analysis(
    gray: np.ndarray,
    ink_bin: np.ndarray,
    inv_scale: float = 1.0,
) -> Dict[str, Any]:
    h, w = gray.shape[:2]
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(ink_bin, connectivity=8)

    dots: List[Tuple[float, float, int, int]] = []
    for lbl in range(1, num_labels):
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if not (2 <= cw <= 8 and 2 <= ch <= 8 and 3 <= area <= 45):
            continue
        ar = cw / float(ch + 1e-6)
        if not (0.45 <= ar <= 2.2):
            continue
        if area / float(cw * ch + 1e-6) < 0.40:
            continue
        dots.append((float(centroids[lbl][0]), float(centroids[lbl][1]), cw, ch))

    if len(dots) < 8:
        return {"score": 0.0, "confidence": 60.0, "evidences": [], "meta": {"dot_lines_found": 0, "gaps_flagged": 0}}

    dots.sort(key=lambda d: d[1])
    lines: List[List[Tuple[float, float, int, int]]] = []
    for d in dots:
        placed = False
        for ln in reversed(lines[-4:]):
            med_y = float(np.median([p[1] for p in ln]))
            if abs(d[1] - med_y) <= 4.0:
                ln.append(d)
                placed = True
                break
        if not placed:
            lines.append([d])

    valid_lines = []
    for ln in lines:
        if len(ln) < 8:
            continue
        ln.sort(key=lambda d: d[0])
        xs = np.array([d[0] for d in ln], dtype=np.float32)
        dxs = np.diff(xs)
        small_dxs = dxs[(dxs >= 4.0) & (dxs <= 28.0)]
        if small_dxs.size < 6:
            continue
        pitch = float(np.median(small_dxs))
        periodic_ratio = float(np.mean(np.abs(small_dxs - pitch) <= max(2.2, 0.22 * pitch)))
        if periodic_ratio < 0.65:
            continue
        valid_lines.append((ln, pitch, float(np.median([d[1] for d in ln]))))

    if not valid_lines:
        return {"score": 0.0, "confidence": 60.0, "evidences": [], "meta": {"dot_lines_found": 0, "gaps_flagged": 0}}

    evidences: List[Dict[str, Any]] = []
    score = 0.0

    for ln_idx, (ln, pitch, y_line) in enumerate(valid_lines):
        xs = [d[0] for d in ln]
        yi = int(round(y_line))
        x_min, x_max = int(max(0, xs[0])), int(min(w - 1, xs[-1]))
        strip = gray[max(0, yi - 10) : min(h, yi + 10), x_min:x_max]
        strip_bg = strip[strip > 170]
        line_bg_mean = float(np.mean(strip_bg)) if strip_bg.size > 30 else 240.0

        for i in range(len(xs) - 1):
            x_left = xs[i]
            x_right = xs[i + 1]
            gap = x_right - x_left
            if gap < max(24.0, 2.8 * pitch) or gap > 0.48 * w:
                continue

            n_expected = int(round(gap / pitch)) - 1
            if n_expected < 2:
                continue

            blank_slots = 0
            for k in range(1, n_expected + 1):
                xk = int(round(x_left + k * pitch))
                ry1, ry2 = max(0, yi - 4), min(h, yi + 5)
                rx1, rx2 = max(0, xk - 3), min(w, xk + 4)
                if float(np.mean(ink_bin[ry1:ry2, rx1:rx2] > 0)) < 0.02:
                    blank_slots += 1

            blank_ratio = blank_slots / float(n_expected)
            if blank_slots < 2 or blank_ratio < 0.45:
                continue

            gx1, gx2 = int(round(x_left + 4)), int(round(x_right - 4))
            gy1, gy2 = max(0, yi - 28), min(h, yi + 10)
            above_ink_px = int(np.sum(ink_bin[gy1:gy2, gx1:gx2] > 0))
            gap_patch = gray[max(0, yi - 8) : min(h, yi + 8), gx1:gx2]
            gap_bg = gap_patch[gap_patch > 170]
            gap_bg_mean = float(np.mean(gap_bg)) if gap_bg.size > 15 else line_bg_mean
            brighter_patch = (gap_bg_mean - line_bg_mean) >= 5.0

            if above_ink_px < 18 and not brighter_patch:
                continue

            conf = min(93.0, round(68.0 + min(15.0, blank_slots * 2.5) + (8.0 if brighter_patch else 0.0), 1))
            score = max(score, min(88.0, round(64.0 + min(18.0, blank_slots * 3.0) + (6.0 if brighter_patch else 0.0), 2)))

            evidences.append({
                "rule_code": "DOTLINE-01",
                "layer_name": "combined",
                "severity": "critical" if (brighter_patch and blank_slots >= 3) else "high",
                "confidence": conf,
                "bbox": [int(gx1 * inv_scale), int(gy1 * inv_scale), int(gx2 * inv_scale), int(gy2 * inv_scale)],
                "role_in_graph": "target",
                "title_fa": "گسستگی غیرعادی خط‌چین چاپی فرم (DOTLINE-01)",
                "description_fa": (
                    f"در امتداد خط‌چین منظم فرم (فاصله نقطه‌ها {pitch:.1f} پیکسل)، تعداد {blank_slots} نقطه متوالی "
                    f"از {n_expected} نقطه مورد انتظار به‌طور غیرطبیعی پاک شده است "
                    "(نشانه پاک‌کردگی یا وصله سفید روی خط‌چین جهت تغییر مبلغ یا تاریخ)."
                ),
                "metadata": {
                    "line_index": ln_idx,
                    "pitch_px": round(pitch, 2),
                    "expected_dots": n_expected,
                    "blank_dots": blank_slots,
                    "brighter_patch": brighter_patch,
                },
            })

    evidences.sort(key=lambda e: e["confidence"], reverse=True)
    evidences = evidences[:4]

    return {
        "score": score,
        "confidence": 86.0 if evidences else 62.0,
        "evidences": evidences,
        "meta": {"dot_lines_found": len(valid_lines), "gaps_flagged": len(evidences)},
    }
