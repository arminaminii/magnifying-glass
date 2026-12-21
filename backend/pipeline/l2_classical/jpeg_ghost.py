"""Layer 2.1b — JPEG Ghost Detection & 8x8 Block Artifact Grid (BAG) Misalignment."""
from typing import Any, Dict, List
import cv2
import numpy as np
from .heatmap_utils import apply_med_roi_exclusion, encode_rgba_heatmap, extract_hotspot_boxes, normalize_map


def run_jpeg_ghost_and_grid(
    image_bgr: np.ndarray,
    is_jpeg: bool = True,
    med_roi_masks: List[List[int]] = None,
) -> Dict[str, Any]:
    """Compute multi-quality JPEG Ghost map and 8x8 DCT Block Artifact Grid (BAG) anomaly map."""
    h, w = image_bgr.shape[:2]
    scale = min(1.0, 900.0 / max(h, w))
    work = cv2.resize(image_bgr, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else image_bgr
    wh, ww = work.shape[:2]
    inv_scale = 1.0 / scale

    # --- Part A: 8x8 Block Artifact Grid (BAG) on luminance channel ---
    # Compute on raw unscaled image (up to 1600px crop-free) so 8x8 phase isn't shifted by resize!
    raw_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rh, rw = raw_gray.shape[:2]
    # Second-order horizontal and vertical differences
    d2_x = np.abs(raw_gray[:, 2:] - 2.0 * raw_gray[:, 1:-1] + raw_gray[:, :-2])
    d2_y = np.abs(raw_gray[2:, :] - 2.0 * raw_gray[1:-1, :] + raw_gray[:-2, :])

    # Measure energy on 8x8 block boundaries (index % 8 == 6 or 7) vs interior
    gx = np.zeros((rh, rw), dtype=np.float32)
    gy = np.zeros((rh, rw), dtype=np.float32)
    gx[:, 1:-1] = d2_x
    gy[1:-1, :] = d2_y

    # Aggregate into 8x8 grid cells: ratio of boundary energy to interior energy
    gh, gw = rh // 8, rw // 8
    grid_anomaly = np.zeros((max(1, gh), max(1, gw)), dtype=np.float32)
    if gh >= 4 and gw >= 4:
        gx_c = gx[: gh * 8, : gw * 8].reshape(gh, 8, gw, 8)
        gy_c = gy[: gh * 8, : gw * 8].reshape(gh, 8, gw, 8)
        # Boundary lines are col 7 and row 7; interior is cols 2..5 and rows 2..5
        bnd_x = np.mean(gx_c[:, :, :, 7], axis=1)
        int_x = np.mean(gx_c[:, :, :, 2:6], axis=(1, 3)) + 0.5
        bnd_y = np.mean(gy_c[:, 7, :, :], axis=2)
        int_y = np.mean(gy_c[:, 2:6, :, :], axis=(1, 3)) + 0.5
        blockiness = 0.5 * (bnd_x / int_x + bnd_y / int_y)

        # Misaligned pasted regions show sudden deviation from global blockiness level
        med_blk = float(np.median(blockiness))
        mad_blk = float(np.median(np.abs(blockiness - med_blk))) + 0.08
        grid_anomaly = np.abs(blockiness - med_blk) / (1.4826 * mad_blk)

    grid_full = cv2.resize(grid_anomaly, (ww, wh), interpolation=cv2.INTER_LINEAR)
    grid_full = cv2.GaussianBlur(grid_full, (9, 9), 0)
    grid_full = apply_med_roi_exclusion(grid_full, med_roi_masks or [], scale=scale)
    grid_norm = normalize_map(grid_full, low_pct=30.0, high_pct=99.2)

    # --- Part B: Multi-Quality JPEG Ghost ---
    qualities = (65, 75, 85, 95)
    diff_stack = []
    for q in qualities:
        ok, enc = cv2.imencode(".jpg", work, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            continue
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        d = np.mean(np.abs(work.astype(np.float32) - dec.astype(np.float32)), axis=2)
        d = cv2.GaussianBlur(d, (15, 15), 0)
        diff_stack.append(d)

    ghost_norm = np.zeros((wh, ww), dtype=np.float32)
    ghost_peak = 0.0
    if len(diff_stack) == len(qualities):
        stack = np.stack(diff_stack, axis=0)  # (Q, H, W)
        # For each quality, normalize spatially and find areas where one quality gives anomalously low error
        # compared to its neighbors (classic Farid JPEG Ghost formulation)
        ghost_maps = []
        for qi in range(len(qualities)):
            layer = stack[qi]
            l_min = float(np.percentile(layer, 2))
            l_max = float(np.percentile(layer, 98))
            if l_max - l_min > 1e-4:
                norm_q = np.clip((layer - l_min) / (l_max - l_min), 0.0, 1.0)
                # Ghost stands out as a localized deviation from the local mean
                local_avg = cv2.GaussianBlur(norm_q, (51, 51), 0)
                ghost_maps.append(np.abs(norm_q - local_avg))
        if ghost_maps:
            ghost_raw = np.max(np.stack(ghost_maps, axis=0), axis=0)
            ghost_raw = apply_med_roi_exclusion(ghost_raw, med_roi_masks or [], scale=scale)
            ghost_peak = float(np.percentile(ghost_raw, 99.5))
            ghost_norm = normalize_map(ghost_raw, low_pct=35.0, high_pct=99.5)

    # Combine BAG and Ghost into the jpeg_grid visual layer
    combined_grid = np.clip(0.55 * grid_norm + 0.45 * ghost_norm, 0.0, 1.0)
    grid_png = encode_rgba_heatmap(combined_grid, colormap=cv2.COLORMAP_PLASMA, alpha_floor=0.25)

    evidences: List[Dict[str, Any]] = []
    score = 0.0
    peak_grid_z = float(np.percentile(grid_full, 99.5)) if grid_full.size else 0.0

    if is_jpeg and peak_grid_z >= 4.0:
        hotspots = extract_hotspot_boxes(combined_grid, threshold=0.74, min_area_ratio=0.0015, max_boxes=3, scale_to_raw=inv_scale)
        if hotspots:
            score = min(74.0, round(25.0 + (peak_grid_z - 3.5) * 9.5, 2))
            for box, peak in hotspots:
                evidences.append({
                    "rule_code": "JPEG-GRID-MISALIGN",
                    "layer_name": "jpeg_grid",
                    "severity": "high" if peak_grid_z >= 5.5 else "medium",
                    "confidence": min(86.0, round(55.0 + peak * 28.0, 1)),
                    "bbox": box,
                    "role_in_graph": "standalone",
                    "title_fa": "ناهم‌ترازی شبکه ۸×۸ و شبح فشرده‌سازی JPEG",
                    "description_fa": (
                        f"الگوی بلوک‌های ۸×۸ JPEG یا تاریخچه فشرده‌سازی در این بخش با بقیه صفحه هم‌خوانی ندارد "
                        f"(Grid Z={peak_grid_z:.1f}، Ghost={ghost_peak:.2f})."
                    ),
                    "metadata": {"peak_grid_z": round(peak_grid_z, 2), "ghost_peak": round(ghost_peak, 3)},
                })

    return {
        "score": score,
        "confidence": 68.0 if evidences else 58.0,
        "evidences": evidences,
        "heatmap_norm": combined_grid,
        "heatmap_png": grid_png,
        "meta": {"is_jpeg": is_jpeg, "peak_grid_z": round(peak_grid_z, 2), "ghost_peak": round(ghost_peak, 3)},
    }
