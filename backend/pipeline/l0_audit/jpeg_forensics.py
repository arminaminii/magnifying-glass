"""Layer 0.3 — JPEG DQT Fingerprinting & Embedded EXIF Thumbnail Structural Diff."""
import io
from typing import Any, Dict, List, Optional
import numpy as np
from PIL import Image

IJG_Q50_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
], dtype=np.float32)

ADOBE_SIGNATURES = {
    "Adobe Photoshop (Save As Q12)": [1, 1, 1, 1, 1, 1, 1, 1],
    "Adobe Photoshop (Save As Q10)": [2, 2, 2, 2, 3, 4, 5, 6],
    "Adobe Photoshop (Save As Q8)": [4, 3, 4, 4, 5, 7, 9, 11],
}


def _estimate_ijg_quality(luma_table: List[int]) -> Dict[str, Any]:
    arr = np.array(luma_table[:64], dtype=np.float32)
    if arr.size < 64:
        return {"estimated_quality": None, "profile": "unknown", "ijg_match_error": None}
    if np.all(arr == 1):
        return {"estimated_quality": 100, "profile": "Adobe/Lossless-Q100", "ijg_match_error": 0.0}

    best_q, best_err = 75, float("inf")
    for q in range(10, 101):
        scale = (5000.0 / q) if q < 50 else (200.0 - 2.0 * q)
        pred = np.clip(np.floor((IJG_Q50_LUMA * scale + 50.0) / 100.0), 1, 255)
        err = float(np.mean(np.abs(arr - pred)))
        if err < best_err:
            best_err = err
            best_q = q

    prefix = [int(x) for x in arr[:8]]
    profile = f"Standard IJG/libjpeg (~Q{best_q})" if best_err < 1.2 else f"Non-Standard / Custom DQT (~Q{best_q})"
    for label, sig in ADOBE_SIGNATURES.items():
        if prefix == sig and best_err >= 0.8:
            profile = label
            break

    return {
        "estimated_quality": best_q,
        "profile": profile,
        "ijg_match_error": round(best_err, 3),
        "luma_dc": int(arr[0]),
        "luma_mean": round(float(np.mean(arr)), 2),
    }


def _extract_embedded_thumbnail(file_bytes: bytes) -> Optional[bytes]:
    """Extract embedded JPEG thumbnail inside EXIF APP1 segment (FF E1 -> nested FF D8 FF..FF D9)."""
    pos = 2
    n = len(file_bytes)
    while pos + 4 < n:
        idx = file_bytes.find(b"\xff\xe1", pos)
        if idx == -1 or idx + 4 > n:
            return None
        seg_len = int.from_bytes(file_bytes[idx + 2 : idx + 4], "big")
        app1 = file_bytes[idx + 4 : idx + 2 + seg_len]
        soi = app1.find(b"\xff\xd8\xff")
        if soi != -1:
            eoi = app1.find(b"\xff\xd9", soi + 3)
            if eoi != -1:
                return app1[soi : eoi + 2]
        pos = idx + 2 + max(2, seg_len)
    return None


def run_jpeg_audit(file_bytes: bytes) -> Dict[str, Any]:
    alerts: List[Dict[str, Any]] = []
    dqt_info: Dict[str, Any] = {}
    thumb_info: Dict[str, Any] = {"has_thumbnail": False}

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            if (img.format or "").upper() != "JPEG":
                return {"is_jpeg": False, "alerts": []}

            qtables = getattr(img, "quantization", None) or {}
            if 0 in qtables:
                dqt_info = _estimate_ijg_quality(list(qtables[0]))
                dqt_info["table_count"] = len(qtables)
                if dqt_info.get("ijg_match_error") is not None and dqt_info["ijg_match_error"] >= 1.5:
                    alerts.append({
                        "code": "JPEG-DQT-CUSTOM",
                        "severity": "info",
                        "message_fa": f"جدول کوانتیزیشن غیراستاندارد شناسایی شد ({dqt_info['profile']}).",
                    })
                if dqt_info.get("estimated_quality") is not None and dqt_info["estimated_quality"] <= 72:
                    alerts.append({
                        "code": "JPEG-LOW-QUALITY",
                        "severity": "info",
                        "message_fa": f"کیفیت فشرده‌سازی JPEG پایین است (~Q{dqt_info['estimated_quality']}).",
                    })

            thumb_bytes = _extract_embedded_thumbnail(file_bytes)
            if thumb_bytes:
                try:
                    with Image.open(io.BytesIO(thumb_bytes)) as th_img:
                        th_rgb = np.array(th_img.convert("RGB"), dtype=np.float32)
                        main_resized = np.array(
                            img.convert("RGB").resize((th_img.width, th_img.height), Image.Resampling.BILINEAR),
                            dtype=np.float32,
                        )
                        mae = float(np.mean(np.abs(th_rgb - main_resized)))
                        t_flat = th_rgb.flatten() - np.mean(th_rgb)
                        m_flat = main_resized.flatten() - np.mean(main_resized)
                        denom = float(np.linalg.norm(t_flat) * np.linalg.norm(m_flat)) + 1e-6
                        corr = float(np.dot(t_flat, m_flat) / denom)
                        mismatch = (corr < 0.88) or (mae > 24.0)
                        thumb_info = {
                            "has_thumbnail": True,
                            "thumb_size": [th_img.width, th_img.height],
                            "mae": round(mae, 2),
                            "correlation": round(corr, 4),
                            "mismatch_detected": mismatch,
                        }
                        if mismatch:
                            alerts.append({
                                "code": "EXIF-THUMB-DIFF",
                                "severity": "critical",
                                "message_fa": (
                                    f"مغایرت شدید بین تصویر اصلی و Thumbnail ذخیره‌شده در EXIF "
                                    f"(همبستگی {corr:.2f}، خطا {mae:.1f}) — نشانه قوی ویرایش پس از عکاسی!"
                                ),
                            })
                except Exception:
                    thumb_info = {"has_thumbnail": True, "parse_error": True}
    except Exception as exc:
        return {"is_jpeg": False, "error": str(exc), "alerts": []}

    return {"is_jpeg": True, "dqt": dqt_info, "thumbnail": thumb_info, "alerts": alerts}
