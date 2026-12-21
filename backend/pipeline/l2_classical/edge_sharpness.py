"""Helper: Local Edge Sharpness Heatmap (Laplacian Energy) for the 8-Layer Forensic Canvas."""
from typing import Any, Dict, List
import cv2
import numpy as np
from .heatmap_utils import apply_med_roi_exclusion, encode_rgba_heatmap, normalize_map


def build_edge_sharpness_map(image_bgr: np.ndarray, med_roi_masks: List[List[int]] = None) -> Dict[str, Any]:
    h, w = image_bgr.shape[:2]
    scale = min(1.0, 900.0 / max(h, w))
    work = cv2.resize(image_bgr, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else image_bgr
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    sharp_local = cv2.GaussianBlur(lap, (13, 13), 0)
    sharp_local = apply_med_roi_exclusion(sharp_local, med_roi_masks or [], scale=scale)
    norm_map = normalize_map(sharp_local, low_pct=20.0, high_pct=99.2)
    png = encode_rgba_heatmap(norm_map, colormap=cv2.COLORMAP_MAGMA, alpha_floor=0.22)
    return {"heatmap_norm": norm_map, "heatmap_png": png}
