"""Shared No-OCR Glyph Extraction, Stroke Width Transform (SWT), Shape Features & Row Grouping."""
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np


def apply_med_roi_mask_u8(bin_img: np.ndarray, med_roi_masks: List[List[int]], scale: float = 1.0) -> np.ndarray:
    if not med_roi_masks:
        return bin_img
    out = bin_img.copy()
    h, w = out.shape[:2]
    for box in med_roi_masks:
        if not box or len(box) != 4:
            continue
        x1 = max(0, int(box[0] * scale))
        y1 = max(0, int(box[1] * scale))
        x2 = min(w, int(box[2] * scale))
        y2 = min(h, int(box[3] * scale))
        if x2 > x1 and y2 > y1:
            out[y1:y2, x1:x2] = 0
    return out


def compute_ink_mask(gray: np.ndarray, med_roi_masks: List[List[int]] = None, scale: float = 1.0) -> np.ndarray:
    """Adaptive local thresholding to extract printed/handwritten ink cleanly under uneven illumination."""
    # Use adaptive Gaussian threshold combined with global contrast guard so faint paper noise isn't binarized
    adapt = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 14
    )
    paper_med = float(np.median(gray))
    global_ink = (gray < max(40.0, paper_med - 28.0)).astype(np.uint8) * 255
    ink = cv2.bitwise_and(adapt, global_ink)
    return apply_med_roi_mask_u8(ink, med_roi_masks or [], scale=scale)


def extract_glyphs(
    gray: np.ndarray,
    ink_bin: np.ndarray,
    hp_residual: np.ndarray,
    lap_norm: np.ndarray,
) -> List[Dict[str, Any]]:
    """Extract individual glyph connected components with rich No-OCR shape, stroke & forensic features."""
    h, w = gray.shape[:2]
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(ink_bin, connectivity=8)

    # Precompute global Distance Transform on ink for fast Stroke Width Transform (SWT) estimation
    dist_map = cv2.distanceTransform((ink_bin > 0).astype(np.uint8), cv2.DIST_L2, 3)

    glyphs: List[Dict[str, Any]] = []
    min_h = max(7, int(h * 0.007))
    max_h = max(48, int(h * 0.095))
    max_w = max(60, int(w * 0.14))

    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])

        if ch < min_h or ch > max_h or cw < 3 or cw > max_w:
            continue
        if area < 14:
            continue
        ar = cw / float(ch + 1e-6)
        if ar > 5.5 or ar < 0.12:
            continue

        comp_mask = (labels[y : y + ch, x : x + cw] == lbl)
        # Stroke width: 2 * median distance-to-boundary on the skeleton/ridge (top 40% of dist values)
        d_vals = dist_map[y : y + ch, x : x + cw][comp_mask]
        if d_vals.size == 0:
            continue
        ridge_thresh = float(np.percentile(d_vals, 60))
        ridge_vals = d_vals[d_vals >= ridge_thresh]
        swt_med = float(2.0 * np.median(ridge_vals)) if ridge_vals.size else float(2.0 * np.mean(d_vals))

        # Euler number (1 - number of internal holes) via contour hierarchy
        mask_u8 = (comp_mask.astype(np.uint8)) * 255
        contours, hierarchy = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = 0
        if hierarchy is not None and len(hierarchy) > 0:
            # Child contours (parent != -1) are internal holes (e.g., 0, 4, 6, 8, 9, ه, و)
            holes = int(np.sum(hierarchy[0][:, 3] != -1))
        euler = 1 - holes

        # Hu Moments (log-transformed, scale/translation invariant)
        m = cv2.moments(mask_u8)
        hu = cv2.HuMoments(m).flatten()
        hu_log = [float(-np.sign(v) * np.log10(abs(v) + 1e-12)) for v in hu[:4]]

        # Ink intensity & normalized edge sharpness
        roi_gray = gray[y : y + ch, x : x + cw]
        ink_mean = float(np.mean(roi_gray[comp_mask]))
        edge_zone = cv2.dilate(mask_u8, np.ones((3, 3), np.uint8)) > 0
        sharpness = float(np.percentile(lap_norm[y : y + ch, x : x + cw][edge_zone], 85)) if np.any(edge_zone) else 0.0

        # Background ring noise around the glyph (4px padding excluding ink)
        pad = 4
        ry1, ry2 = max(0, y - pad), min(h, y + ch + pad)
        rx1, rx2 = max(0, x - pad), min(w, x + cw + pad)
        ring_ink = ink_bin[ry1:ry2, rx1:rx2] > 0
        ring_bg = ~cv2.dilate(ring_ink.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        ring_hp = hp_residual[ry1:ry2, rx1:rx2]
        bg_noise_std = float(np.std(ring_hp[ring_bg])) if int(np.sum(ring_bg)) >= 12 else 0.0
        bg_mean = float(np.mean(gray[ry1:ry2, rx1:rx2][ring_bg])) if int(np.sum(ring_bg)) >= 12 else 255.0

        glyphs.append({
            "id": lbl,
            "bbox": [x, y, x + cw, y + ch],
            "x": x, "y": y, "w": cw, "h": ch,
            "cx": float(centroids[lbl][0]),
            "cy": float(centroids[lbl][1]),
            "baseline_y": float(y + ch),
            "area": area,
            "aspect_ratio": round(ar, 3),
            "fill_ratio": round(area / float(cw * ch + 1e-6), 3),
            "swt": round(swt_med, 3),
            "euler": euler,
            "hu": hu_log,
            "ink_mean": round(ink_mean, 2),
            "sharpness": round(sharpness, 4),
            "bg_noise_std": round(bg_noise_std, 3),
            "bg_mean": round(bg_mean, 2),
        })

    return glyphs


def group_glyphs_into_rows(glyphs: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group glyphs into horizontal text lines based on vertical overlap / center proximity."""
    if not glyphs:
        return []
    sorted_g = sorted(glyphs, key=lambda g: g["cy"])
    rows: List[List[Dict[str, Any]]] = []

    for g in sorted_g:
        placed = False
        for row in reversed(rows[-5:]):
            row_cy = float(np.median([x["cy"] for x in row]))
            row_h = float(np.median([x["h"] for x in row]))
            if abs(g["cy"] - row_cy) <= max(8.0, 0.65 * max(row_h, g["h"])):
                row.append(g)
                placed = True
                break
        if not placed:
            rows.append([g])

    # Sort glyphs inside each row left-to-right by x
    for row in rows:
        row.sort(key=lambda g: g["x"])
    return rows
