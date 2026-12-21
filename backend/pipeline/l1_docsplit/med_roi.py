"""Layer 1.3 — MED-ROI-EXCLUDE: Mask Embedded Medical Imaging Sub-Frames (Endoscopy/Ultrasound)."""
from typing import Any, Dict, List
import cv2
import numpy as np


def detect_medical_roi_masks(image_bgr: np.ndarray) -> Dict[str, Any]:
    h, w = image_bgr.shape[:2]
    total_area = float(h * w)
    if total_area <= 0 or h < 200 or w < 200:
        return {"med_roi_masks": [], "count": 0}

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    _, dark_mask = cv2.threshold(gray, 155, 255, cv2.THRESH_BINARY_INV)
    closed = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: List[List[int]] = []

    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        if not (0.006 * total_area <= area <= 0.18 * total_area):
            continue
        if not (0.65 <= cw / float(ch + 1e-6) <= 1.65):
            continue
        if cv2.contourArea(cnt) / float(area + 1e-6) < 0.72:
            continue
        roi = gray[y : y + ch, x : x + cw]
        if float(np.mean(roi)) < 165.0 and float(np.std(roi)) > 18.0:
            candidates.append([int(x), int(y), int(x + cw), int(y + ch)])

    masks: List[List[int]] = []
    if len(candidates) >= 2:
        masks = candidates
    elif len(candidates) == 1:
        x1, y1, x2, y2 = candidates[0]
        if (x2 - x1) * (y2 - y1) >= 0.025 * total_area:
            masks = candidates

    return {"med_roi_masks": masks, "count": len(masks)}
