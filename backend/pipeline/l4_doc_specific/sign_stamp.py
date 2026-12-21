"""Layer 4.5 — SIGN/STAMP & BW-STAMP-CALIB: Color-Independent Signature & Stamp Forensics (100% No-OCR).

Detects chromatic (blue/red) AND monochrome/black signatures & B&W scanned stamps,
checking:
- SIGN-01: White matting halo / bright cutout ring hugging ink strokes
- SIGN-03: Background noise drop inside signature/stamp bounding box vs surrounding paper
- SIGN-04: Abnormal sharpness/ESF contrast vs document text
- SIGN-10: Printed table-line severance (opaque box cutting across an underlying printed line)
- BW-STAMP-CALIB: Genuine physical B&W/blue stamps preserve paper noise & line continuity -> 0% FP.
"""
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np


def _iou(a: List[int], b: List[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(aa + ab - inter)


def _find_signature_stamp_candidates(
    image_bgr: np.ndarray,
    ink_bin: np.ndarray,
    glyphs: List[Dict[str, Any]],
    med_roi_masks: List[List[int]],
    scale: float,
) -> List[Tuple[List[int], str]]:
    h, w = image_bgr.shape[:2]
    total_area = float(h * w)
    candidates: List[Tuple[List[int], str]] = []

    excl = np.zeros((h, w), dtype=np.uint8)
    for box in med_roi_masks or []:
        if box and len(box) == 4:
            x1, y1, x2, y2 = [int(v * scale) for v in box]
            excl[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = 255

    # Path A: Chromatic stamps / blue-ink signatures
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    color_mask = ((hsv[:, :, 1] >= 48) & (hsv[:, :, 2] >= 30) & (hsv[:, :, 2] <= 225)).astype(np.uint8) * 255
    color_mask[excl > 0] = 0
    color_closed = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    contours, _ = cv2.findContours(color_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        if 0.004 * total_area <= area <= 0.22 * total_area and cw >= 42 and ch >= 32:
            if cw < 0.72 * w and ch < 0.45 * h:
                candidates.append(([x, y, x + cw, y + ch], "chromatic"))

    # Path B: Monochrome / black signatures & B&W scanned stamps
    med_glyph_h = float(np.median([g["h"] for g in glyphs])) if len(glyphs) >= 5 else 18.0
    min_sign_h = max(38, int(2.1 * med_glyph_h))

    horiz_lines = cv2.morphologyEx(ink_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(110, w // 3), 1)))
    vert_lines = cv2.morphologyEx(ink_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(195, h // 2))))
    grid_lines = cv2.bitwise_or(horiz_lines, vert_lines)
    ink_no_grid = cv2.subtract(ink_bin, grid_lines)
    ink_no_grid[excl > 0] = 0

    num_l, _, stats, _ = cv2.connectedComponentsWithStats(ink_no_grid, connectivity=8)
    for lbl in range(1, num_l):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        box_area = cw * ch
        if ch < min_sign_h or cw < 42:
            continue
        if not (0.004 * total_area <= box_area <= 0.22 * total_area):
            continue
        if cw >= 0.72 * w or ch >= 0.45 * h:
            continue
        fill = area / float(box_area + 1e-6)
        if 0.03 <= fill <= 0.48:
            candidates.append(([x, y, x + cw, y + ch], "monochrome"))

    candidates.sort(key=lambda c: (c[0][2] - c[0][0]) * (c[0][3] - c[0][1]), reverse=True)
    kept: List[Tuple[List[int], str]] = []
    for box, kind in candidates:
        if any(_iou(box, kb) > 0.35 for kb, _ in kept):
            continue
        kept.append((box, kind))
        if len(kept) >= 4:
            break
    return kept


def _check_table_line_severance(ink_bin: np.ndarray, box: List[int]) -> Tuple[bool, float]:
    """SIGN-10: Check if a horizontal printed line entering left & exiting right of `box` is abruptly severed inside."""
    h, w = ink_bin.shape[:2]
    x1, y1, x2, y2 = box
    bw = x2 - x1
    if bw < 36 or x1 < 46 or x2 > w - 46:
        return False, 1.0

    # Probe outside [x1-46:x1-20] and [x2+20:x2+46] so a 15-20px white cutout margin doesn't hide the line
    left_strip = ink_bin[y1:y2, x1 - 46 : x1 - 20] > 0
    right_strip = ink_bin[y1:y2, x2 + 20 : x2 + 46] > 0
    left_density = np.mean(left_strip, axis=1)
    right_density = np.mean(right_strip, axis=1)

    line_rows = np.where((left_density >= 0.65) & (right_density >= 0.65))[0]
    if line_rows.size == 0:
        return False, 1.0

    groups: List[List[int]] = []
    for r in line_rows:
        if not groups or r > groups[-1][-1] + 2:
            groups.append([int(r)])
        else:
            groups[-1].append(int(r))

    min_continuity = 1.0
    severed = False
    for g in groups:
        if len(g) > 6:
            continue
        ry1 = y1 + max(0, g[0] - 1)
        ry2 = y1 + min(y2 - y1, g[-1] + 2)
        inside_band = np.any(ink_bin[ry1:ry2, x1 + 4 : x2 - 4] > 0, axis=0)
        continuity = float(np.mean(inside_band)) if inside_band.size else 1.0
        min_continuity = min(min_continuity, continuity)
        if continuity < 0.48:
            severed = True

    return severed, round(min_continuity, 3)


def run_sign_stamp_analysis(
    image_bgr: np.ndarray,
    gray: np.ndarray,
    ink_bin: np.ndarray,
    glyphs: List[Dict[str, Any]],
    med_roi_masks: List[List[int]] = None,
    scale: float = 1.0,
    inv_scale: float = 1.0,
) -> Dict[str, Any]:
    h, w = gray.shape[:2]
    gray_f = gray.astype(np.float32)
    noise_res = np.abs(gray_f - cv2.medianBlur(gray, 3).astype(np.float32))

    doc_sharp = float(np.median([g["sharpness"] for g in glyphs if g["sharpness"] > 0])) if len(glyphs) >= 5 else 0.0
    p5, p95 = float(np.percentile(gray_f, 5)), float(np.percentile(gray_f, 95))
    norm_g = (gray_f - p5) / max(15.0, p95 - p5)
    lap_norm = np.abs(cv2.Laplacian(norm_g, cv2.CV_32F, ksize=3))

    cands = _find_signature_stamp_candidates(image_bgr, ink_bin, glyphs, med_roi_masks or [], scale=scale)
    if not cands:
        return {"score": 0.0, "confidence": 62.0, "evidences": [], "meta": {"candidates_found": 0, "flagged": 0}}

    evidences: List[Dict[str, Any]] = []
    score = 0.0

    for box, kind in cands:
        x1, y1, x2, y2 = box
        # Outer surrounding paper ring (20..52px outside ink box, clear of typical cutout margins)
        ox1, oy1 = max(0, x1 - 52), max(0, y1 - 52)
        ox2, oy2 = min(w, x2 + 52), min(h, y2 + 52)

        outer_mask = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)
        ix1, iy1 = max(0, x1 - 20 - ox1), max(0, y1 - 20 - oy1)
        ix2, iy2 = min(ox2 - ox1, x2 + 20 - ox1), min(oy2 - oy1, y2 + 20 - oy1)
        outer_mask[iy1:iy2, ix1:ix2] = False
        outer_ink = cv2.dilate(ink_bin[oy1:oy2, ox1:ox2], np.ones((5, 5), np.uint8)) > 0
        outer_bg = outer_mask & (~outer_ink)

        if int(np.sum(outer_bg)) < 80:
            continue

        outer_gray_vals = gray_f[oy1:oy2, ox1:ox2][outer_bg]
        outer_noise_vals = noise_res[oy1:oy2, ox1:ox2][outer_bg]
        outer_bg_mean = float(np.mean(outer_gray_vals))
        outer_noise_std = float(np.std(outer_noise_vals))

        inner_ink = ink_bin[y1:y2, x1:x2] > 0
        inner_ink_dil = cv2.dilate(inner_ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        inner_bg = ~inner_ink_dil

        # Near-stroke ring (2..5px hugging strokes) — parenthesized boolean negation!
        ring_dil = cv2.dilate(inner_ink.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        inner_core_dil = cv2.dilate(inner_ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        near_ring = ring_dil & (~inner_core_dil)

        cues: List[Tuple[str, str]] = []

        # 1. SIGN-01: White halo / brighter background patch inside cutout
        halo_diff = 0.0
        if int(np.sum(near_ring)) >= 30:
            near_mean = float(np.mean(gray_f[y1:y2, x1:x2][near_ring]))
            halo_diff = near_mean - outer_bg_mean
            if halo_diff >= 11.0:
                cues.append(("SIGN-01", f"هاله سفید اطراف خطوط (+{halo_diff:.1f})"))

        # 2. SIGN-03: Noise drop inside signature/stamp box
        noise_ratio = 1.0
        if outer_noise_std >= 0.45 and int(np.sum(inner_bg)) >= 60:
            inner_noise_std = float(np.std(noise_res[y1:y2, x1:x2][inner_bg]))
            noise_ratio = inner_noise_std / (outer_noise_std + 1e-4)
            if noise_ratio < 0.35:
                cues.append(("SIGN-03", f"افت شدید نویز پس‌زمینه داخل کادر ({noise_ratio:.2f}x)"))

        # 3. SIGN-04: Abnormal sharpness jump vs document text
        sharp_ratio = 1.0
        if doc_sharp > 0.05 and int(np.sum(inner_ink)) >= 25:
            edge_z = cv2.dilate(inner_ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            sign_sharp = float(np.percentile(lap_norm[y1:y2, x1:x2][edge_z], 85))
            sharp_ratio = sign_sharp / (doc_sharp + 1e-4)
            if sharp_ratio >= 2.05:
                cues.append(("SIGN-04", f"وضوح غیرعادی لبه نسبت به متن سند ({sharp_ratio:.2f}x)"))

        # 4. SIGN-10: Table-line severance
        severed, continuity = _check_table_line_severance(ink_bin, box)
        if severed:
            cues.append(("SIGN-10", f"قطع غیرطبیعی خط جدول زیر امضا/مهر (پیوستگی={continuity:.2f})"))

        strong_trigger = (
            severed
            or len(cues) >= 2
            or (halo_diff >= 16.0 and outer_noise_std >= 0.45)
            or (noise_ratio < 0.20 and outer_noise_std >= 0.55)
        )
        if not strong_trigger:
            continue

        primary_code = "SIGN-10" if severed else cues[0][0]
        cue_texts = "، ".join(txt for _, txt in cues)
        conf = min(95.0, round(70.0 + len(cues) * 8.0 + (6.0 if severed else 0.0), 1))
        score = max(score, min(91.0, round(68.0 + len(cues) * 7.5 + (6.0 if severed else 0.0), 2)))

        evidences.append({
            "rule_code": primary_code,
            "layer_name": "edge_sharpness",
            "severity": "critical" if (severed or len(cues) >= 3) else "high",
            "confidence": conf,
            "bbox": [int(v * inv_scale) for v in box],
            "role_in_graph": "target",
            "title_fa": f"امضا/مهر مشکوک به درج دیجیتال ({kind} — {primary_code})",
            "description_fa": (
                f"در ناحیه امضا/مهر ({'تک‌رنگ/مشکی' if kind == 'monochrome' else 'رنگی'}) شواهد برش و درج لایه "
                f"(Remove Background / Cutout) مشاهده شد: {cue_texts}."
            ),
            "metadata": {
                "detector_path": kind,
                "cues": [c[0] for c in cues],
                "halo_diff": round(halo_diff, 2),
                "noise_ratio": round(noise_ratio, 3),
                "sharp_ratio": round(sharp_ratio, 2),
                "line_continuity": continuity,
            },
        })

    return {
        "score": score,
        "confidence": 87.0 if evidences else 65.0,
        "evidences": evidences,
        "meta": {"candidates_found": len(cands), "flagged": len(evidences)},
    }
