"""Utilities for normalizing anomaly maps, generating transparent RGBA PNG heatmaps, and extracting ROI boxes."""
from typing import List, Tuple
import cv2
import numpy as np


def apply_med_roi_exclusion(mask_or_map: np.ndarray, med_roi_masks: List[List[int]], scale: float = 1.0) -> np.ndarray:
    """Zero out embedded medical imaging sub-frames (MED-ROI-EXCLUDE) to prevent false positives."""
    if not med_roi_masks:
        return mask_or_map
    out = mask_or_map.copy()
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


def normalize_map(raw_map: np.ndarray, low_pct: float = 5.0, high_pct: float = 99.2) -> np.ndarray:
    """Robustly normalize a float32 map into [0.0, 1.0]."""
    arr = np.nan_to_num(raw_map.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.percentile(arr, low_pct))
    hi = float(np.percentile(arr, high_pct))
    if hi - lo < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def encode_rgba_heatmap(
    norm_map: np.ndarray,
    colormap: int = cv2.COLORMAP_TURBO,
    max_dim: int = 900,
    alpha_floor: float = 0.15,
) -> bytes:
    """Convert a [0, 1] float anomaly map into a lightweight transparent RGBA PNG."""
    h, w = norm_map.shape[:2]
    if max(h, w) > max_dim:
        s = max_dim / float(max(h, w))
        norm_map = cv2.resize(norm_map, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)

    u8 = np.clip(norm_map * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, colormap)
    # Adaptive alpha: near-zero background is transparent, hotspots are vivid
    alpha_f = np.clip((norm_map - alpha_floor) / max(1e-3, 1.0 - alpha_floor), 0.0, 1.0)
    alpha = (alpha_f * 235.0).astype(np.uint8)
    bgra = cv2.merge([bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2], alpha])
    ok, buf = cv2.imencode(".png", bgra)
    if not ok:
        raise RuntimeError("Failed to encode RGBA heatmap PNG")
    return buf.tobytes()


def extract_hotspot_boxes(
    norm_map: np.ndarray,
    threshold: float = 0.68,
    min_area_ratio: float = 0.0008,
    max_area_ratio: float = 0.35,
    max_boxes: int = 5,
    scale_to_raw: float = 1.0,
) -> List[Tuple[List[int], float]]:
    """Extract contiguous hotspot bounding boxes in raw coordinates with mean intensity score."""
    h, w = norm_map.shape[:2]
    total = float(h * w)
    if total <= 0:
        return []

    binary = (norm_map >= threshold).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: List[Tuple[List[int], float]] = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        if not (min_area_ratio * total <= area <= max_area_ratio * total):
            continue
        roi = norm_map[y : y + ch, x : x + cw]
        peak = float(np.percentile(roi, 92))
        raw_box = [
            int(round(x * scale_to_raw)),
            int(round(y * scale_to_raw)),
            int(round((x + cw) * scale_to_raw)),
            int(round((y + ch) * scale_to_raw)),
        ]
        boxes.append((raw_box, peak))

    boxes.sort(key=lambda item: item[1], reverse=True)
    return boxes[:max_boxes]
