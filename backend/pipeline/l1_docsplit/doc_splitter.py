"""Layer 1.2 — Multi-Document Separation (OpenCV default + Optional YOLOv8-seg / SAM 2 Plugins)."""
from typing import Any, Dict, List, Optional
import cv2
import numpy as np


def _iou(a: List[int], b: List[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _merge_or_filter_boxes(boxes: List[List[int]], min_area: float) -> List[List[int]]:
    boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    kept: List[List[int]] = []
    for box in boxes:
        if (box[2] - box[0]) * (box[3] - box[1]) < min_area:
            continue
        if any(_iou(box, k) > 0.35 for k in kept):
            continue
        if any(box[0] >= k[0] - 8 and box[1] >= k[1] - 8 and box[2] <= k[2] + 8 and box[3] <= k[3] + 8 for k in kept):
            continue
        kept.append(box)
    kept.sort(key=lambda b: (b[1] // 120, -b[0]))
    return kept


def _detect_with_opencv(image_bgr: np.ndarray, max_docs: int = 6) -> List[Dict[str, Any]]:
    h, w = image_bgr.shape[:2]
    total_area = float(h * w)
    if total_area <= 0:
        return []

    scale = min(1.0, 1000.0 / max(h, w))
    small = cv2.resize(image_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else image_bgr
    sh, sw = small.shape[:2]
    s_area = float(sh * sw)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    border_pixels = np.concatenate([
        blur[: max(3, sh // 30), :].flatten(),
        blur[-max(3, sh // 30) :, :].flatten(),
        blur[:, : max(3, sw // 30)].flatten(),
        blur[:, -max(3, sw // 30) :].flatten(),
    ])
    bg_med = float(np.median(border_pixels))
    bg_std = float(np.std(border_pixels))
    candidates: List[List[int]] = []

    # Cue A: Bright paper sheets on darker desk/table background
    if bg_med < 195.0:
        diff = np.clip(blur.astype(np.float32) - bg_med, 0, 255).astype(np.uint8)
        _, mask = cv2.threshold(diff, max(18, int(bg_std * 1.2)), 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            rect_area = cw * ch
            if 0.05 * s_area <= rect_area <= 0.88 * s_area:
                if cv2.contourArea(cnt) / float(rect_area + 1e-6) >= 0.50:
                    candidates.append([int(x / scale), int(y / scale), int((x + cw) / scale), int((y + ch) / scale)])

    # Cue B: Bounded documents separated by clean gutters (collages / scanned multi-receipts)
    if len(candidates) < 2:
        edges = cv2.Canny(blur, 45, 140)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            rect_area = cw * ch
            if 0.06 * s_area <= rect_area <= 0.78 * s_area:
                if 0.20 <= cw / float(ch + 1e-6) <= 4.5:
                    candidates.append([int(x / scale), int(y / scale), int((x + cw) / scale), int((y + ch) / scale)])

    filtered = _merge_or_filter_boxes(candidates, min_area=0.05 * total_area)[:max_docs]
    if len(filtered) >= 2:
        docs = []
        for idx, (x1, y1, x2, y2) in enumerate(filtered, start=1):
            pad = 6
            docs.append({
                "doc_index": idx,
                "bbox_in_parent": [max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)],
                "detector": "opencv_multicue",
                "confidence": 0.78,
            })
        return docs

    return [{
        "doc_index": 1,
        "bbox_in_parent": [0, 0, w, h],
        "detector": "single_full_frame",
        "confidence": 1.0,
    }]


def _detect_with_yolo_plugin(image_bgr: np.ndarray, weights_path: str) -> Optional[List[Dict[str, Any]]]:
    try:
        from ultralytics import YOLO  # type: ignore
    except Exception:
        return None
    if not weights_path:
        return None
    try:
        model = YOLO(weights_path)
        res = model.predict(image_bgr, verbose=False, conf=0.45)[0]
        if res.boxes is None or len(res.boxes) < 2:
            return None
        h, w = image_bgr.shape[:2]
        boxes = [[max(0, int(b.xyxy[0][0])), max(0, int(b.xyxy[0][1])), min(w, int(b.xyxy[0][2])), min(h, int(b.xyxy[0][3]))] for b in res.boxes]
        filtered = _merge_or_filter_boxes(boxes, min_area=0.04 * h * w)
        if len(filtered) < 2:
            return None
        return [{"doc_index": i + 1, "bbox_in_parent": b, "detector": "yolov8_seg", "confidence": 0.90} for i, b in enumerate(filtered)]
    except Exception:
        return None


def _detect_with_sam2_plugin(image_bgr: np.ndarray, weights_path: str) -> Optional[List[Dict[str, Any]]]:
    """Optional SAM 2 automatic mask generator plugin for complex overlapping sheets."""
    try:
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator  # type: ignore
        from sam2.build_sam import build_sam2  # type: ignore
    except Exception:
        return None
    if not weights_path:
        return None
    try:
        h, w = image_bgr.shape[:2]
        sam = build_sam2("sam2_hiera_s.yaml", weights_path)
        gen = SAM2AutomaticMaskGenerator(sam)
        masks = gen.generate(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        boxes = []
        for m in masks:
            x, y, bw, bh = [int(v) for v in m["bbox"]]
            if 0.05 * h * w <= bw * bh <= 0.85 * h * w:
                boxes.append([x, y, x + bw, y + bh])
        filtered = _merge_or_filter_boxes(boxes, min_area=0.05 * h * w)
        if len(filtered) < 2:
            return None
        return [{"doc_index": i + 1, "bbox_in_parent": b, "detector": "sam2", "confidence": 0.92} for i, b in enumerate(filtered)]
    except Exception:
        return None


def split_documents_in_image(
    image_bgr: np.ndarray,
    backend: str = "opencv",
    weights_path: str = "",
) -> List[Dict[str, Any]]:
    if backend == "yolo" and weights_path:
        res = _detect_with_yolo_plugin(image_bgr, weights_path)
        if res:
            return res
    elif backend == "sam2" and weights_path:
        res = _detect_with_sam2_plugin(image_bgr, weights_path)
        if res:
            return res
    return _detect_with_opencv(image_bgr)
