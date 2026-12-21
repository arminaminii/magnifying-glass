"""Layer 1.4 — Non-Destructive Auxiliary Geometry, Skew & Curvature (LSD + RANSAC + Polynomial/Spline)."""
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np


def _ransac_median_angle(angles_deg: np.ndarray, inlier_tol: float = 1.2) -> Tuple[float, float]:
    if angles_deg.size == 0:
        return 0.0, 0.0
    best_angle = float(np.median(angles_deg))
    best_count = 0
    for candidate in angles_deg[: min(len(angles_deg), 120)]:
        inliers = angles_deg[np.abs(angles_deg - candidate) <= inlier_tol]
        if len(inliers) > best_count:
            best_count = len(inliers)
            best_angle = float(np.median(inliers))
    return round(best_angle, 3), round(best_count / float(len(angles_deg)), 3)


def analyze_document_geometry(image_bgr: np.ndarray, generate_dewarp_preview: bool = False) -> Dict[str, Any]:
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    scale = min(1.0, 1200.0 / max(h, w))
    small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray

    lsd = cv2.createLineSegmentDetector(0)
    lines, _, _, _ = lsd.detect(small)

    horiz_angles: List[float] = []
    if lines is not None:
        for seg in lines:
            x1, y1, x2, y2 = seg[0]
            dx, dy = float(x2 - x1), float(y2 - y1)
            if float(np.hypot(dx, dy)) < 35.0:
                continue
            angle = float(np.degrees(np.arctan2(dy, dx)))
            if angle > 90:
                angle -= 180
            elif angle < -90:
                angle += 180
            if -25.0 <= angle <= 25.0:
                horiz_angles.append(angle)

    angles_arr = np.array(horiz_angles, dtype=np.float32)
    global_skew_deg, inlier_ratio = _ransac_median_angle(angles_arr)
    angle_std_deg = round(float(np.std(angles_arr)), 3) if angles_arr.size >= 3 else 0.0

    # Curvature proxy on foreground ink profile
    _, bin_inv = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    sh, sw = bin_inv.shape
    xs, col_ys = [], []
    step = max(8, sw // 40)
    for x in range(step, sw - step, step):
        ys = np.where(bin_inv[:, x] > 0)[0]
        if ys.size >= 5:
            xs.append(x / float(sw))
            col_ys.append(float(np.median(ys)) / float(sh))

    curvature_residual = 0.0
    if len(xs) >= 6:
        p1 = np.polyval(np.polyfit(xs, col_ys, 1), xs)
        p2 = np.polyval(np.polyfit(xs, col_ys, 2), xs)
        curvature_residual = round(float(np.mean(np.abs(p2 - p1))), 4)

    dewarp_bytes: Optional[bytes] = None
    if generate_dewarp_preview and abs(global_skew_deg) >= 0.4:
        rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), global_skew_deg, 1.0)
        deskewed = cv2.warpAffine(image_bgr, rot_mat, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
        ok, buf = cv2.imencode(".jpg", deskewed, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if ok:
            dewarp_bytes = buf.tobytes()

    return {
        "global_skew_deg": global_skew_deg,
        "skew_inlier_ratio": inlier_ratio,
        "line_angle_std_deg": angle_std_deg,
        "horizontal_line_count": len(horiz_angles),
        "curvature_residual": curvature_residual,
        "dewarp_bytes": dewarp_bytes,
    }
