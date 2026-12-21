"""Layer 0.5 — UI-WRAP-01: Mobile Screenshot Status-Bar & Artificial Canvas Bezel Detector."""
from typing import Any, Dict, List
import cv2
import numpy as np


def detect_ui_wrap(image_bgr: np.ndarray) -> Dict[str, Any]:
    h, w = image_bgr.shape[:2]
    if h < 120 or w < 120:
        return {"ui_wrap_detected": False, "reasons": [], "inner_bbox": [0, 0, w, h], "alerts": []}

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    reasons: List[str] = []

    row_std = np.std(gray, axis=1)
    col_std = np.std(gray, axis=0)
    row_mean = np.mean(gray, axis=1)
    col_mean = np.mean(gray, axis=0)

    def _border_thickness(stds: np.ndarray, means: np.ndarray, reverse: bool = False) -> int:
        seq_s = stds[::-1] if reverse else stds
        seq_m = means[::-1] if reverse else means
        count = 0
        for s, m in zip(seq_s, seq_m):
            if s < 1.8 and m < 246.0:
                count += 1
            else:
                break
        return count

    top_b = _border_thickness(row_std, row_mean, False)
    bot_b = _border_thickness(row_std, row_mean, True)
    left_b = _border_thickness(col_std, col_mean, False)
    right_b = _border_thickness(col_std, col_mean, True)

    min_h, min_w = max(12, int(h * 0.025)), max(12, int(w * 0.025))
    bezel_sides = []
    if top_b >= min_h:
        bezel_sides.append(("top", top_b))
    if bot_b >= min_h:
        bezel_sides.append(("bottom", bot_b))
    if left_b >= min_w:
        bezel_sides.append(("left", left_b))
    if right_b >= min_w:
        bezel_sides.append(("right", right_b))
    if bezel_sides:
        reasons.append("artificial_bezel:" + ",".join(f"{k}={v}px" for k, v in bezel_sides))

    bar_h = max(18, min(72, int(h * 0.055)))
    top_strip = gray[:bar_h, :]
    below_strip = gray[bar_h : min(h, bar_h * 2), :]
    top_bg_ratio = float(np.mean(np.abs(top_strip - np.median(top_strip)) < 6))
    edge_density = float(np.mean(cv2.Canny(top_strip, 80, 180) > 0))
    mean_jump = abs(float(np.median(top_strip)) - float(np.median(below_strip)))

    is_mobile_bar = (
        top_bg_ratio > 0.82
        and 0.004 < edge_density < 0.09
        and (float(np.median(top_strip)) < 45.0 or mean_jump > 28.0)
    )
    if is_mobile_bar:
        reasons.append("mobile_status_bar_top")

    ui_wrap = bool(reasons)
    inner_bbox = [
        left_b if left_b >= min_w else 0,
        top_b if top_b >= min_h else (bar_h if is_mobile_bar else 0),
        w - (right_b if right_b >= min_w else 0),
        h - (bot_b if bot_b >= min_h else 0),
    ]

    alerts = []
    if ui_wrap:
        alerts.append({
            "code": "UI-WRAP-01",
            "severity": "info",
            "message_fa": "حاشیه بوم مصنوعی یا نوار وضعیت اسکرین‌شات موبایل شناسایی شد؛ آستانه خطای کاذب EXIF/JPEG تعدیل می‌شود.",
        })

    return {
        "ui_wrap_detected": ui_wrap,
        "reasons": reasons,
        "bezels": {"top": top_b, "bottom": bot_b, "left": left_b, "right": right_b},
        "inner_bbox": inner_bbox,
        "alerts": alerts,
    }
