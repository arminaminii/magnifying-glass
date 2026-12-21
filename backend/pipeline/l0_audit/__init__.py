"""Layer 0 — Complete File Audit & Metadata Forensics Orchestrator (v0.2)."""
import io
from pathlib import Path
from typing import Any, Dict, List
import cv2
import numpy as np
from PIL import Image
from .hashing import inspect_file_identity
from .jpeg_forensics import run_jpeg_audit
from .metadata_audit import run_metadata_audit
from .pdf_audit import run_pdf_audit
from .ui_wrap import detect_ui_wrap


def _decode_image_bgr(file_bytes: bytes):
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is not None:
        return img
    try:
        with Image.open(io.BytesIO(file_bytes)) as pil_img:
            return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def run_l0_audit(file_bytes: bytes, filename: str, declared_mime: str = "") -> Dict[str, Any]:
    identity = inspect_file_identity(file_bytes, filename, declared_mime=declared_mime)
    detected_mime = identity["detected_mime"]
    suffix = Path(filename).suffix.lower() or ".bin"

    metadata = run_metadata_audit(file_bytes, detected_mime=detected_mime, suffix=suffix)
    jpeg = run_jpeg_audit(file_bytes) if detected_mime == "image/jpeg" else {"is_jpeg": False, "alerts": []}
    pdf = run_pdf_audit(file_bytes) if detected_mime == "application/pdf" else {"is_pdf": False, "alerts": []}

    ui_wrap = {"ui_wrap_detected": False, "reasons": [], "inner_bbox": [], "alerts": []}
    if detected_mime.startswith("image/"):
        img_bgr = _decode_image_bgr(file_bytes)
        if img_bgr is not None:
            ui_wrap = detect_ui_wrap(img_bgr)

    alerts: List[Dict[str, Any]] = []
    alerts.extend(identity.get("alerts", []))
    alerts.extend(metadata.get("alerts", []))
    alerts.extend(jpeg.get("alerts", []))
    alerts.extend(pdf.get("alerts", []))
    alerts.extend(ui_wrap.get("alerts", []))

    return {
        "sha256": identity["sha256"],
        "phash": identity["phash"],
        "dhash": identity["dhash"],
        "detected_mime": detected_mime,
        "extension_spoofed": identity["extension_spoofed"],
        "ui_wrap_detected": ui_wrap["ui_wrap_detected"],
        "triage_alerts": alerts,
        "meta": {
            "layer": "l0_audit",
            "version": "0.2.0",
            "identity": {k: v for k, v in identity.items() if k != "alerts"},
            "metadata": {k: v for k, v in metadata.items() if k != "alerts"},
            "jpeg": {k: v for k, v in jpeg.items() if k != "alerts"},
            "pdf": {k: v for k, v in pdf.items() if k != "alerts"},
            "ui_wrap": {k: v for k, v in ui_wrap.items() if k != "alerts"},
        },
    }
