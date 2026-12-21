"""Layer 0.1 — File Identity (Magic Bytes), SHA-256, pHash & dHash."""
import hashlib
import io
from pathlib import Path
from typing import Any, Dict, Tuple
import cv2
import numpy as np
from PIL import Image

MAGIC_SIGNATURES: Tuple[Tuple[bytes, str], ...] = (
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"%PDF-", "application/pdf"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
    (b"BM", "image/bmp"),
)

EXT_TO_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".pdf": "application/pdf",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}


def detect_magic_mime(file_bytes: bytes) -> str:
    """Detect real MIME type from magic header bytes without trusting file extension."""
    head = file_bytes[:32]
    for sig, mime in MAGIC_SIGNATURES:
        if head.startswith(sig):
            return mime
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    try:
        import magic  # type: ignore
        return magic.from_buffer(file_bytes[:4096], mime=True) or "application/octet-stream"
    except Exception:
        return "application/octet-stream"


def compute_sha256(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def compute_perceptual_hashes(image_bgr: np.ndarray) -> Tuple[str, str]:
    """Compute 64-bit DCT pHash and 64-bit gradient dHash as 16-char hex strings."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr

    # pHash: 32x32 -> 2D DCT -> top-left 8x8 low-frequency block
    resized_p = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct_low = cv2.dct(resized_p)[:8, :8]
    med = float(np.median(dct_low.flatten()[1:]))
    phash_int = 0
    for bit in (dct_low.flatten() > med):
        phash_int = (phash_int << 1) | int(bit)

    # dHash: 9x8 -> horizontal gradient
    resized_d = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    dhash_int = 0
    for bit in (resized_d[:, 1:] > resized_d[:, :-1]).flatten():
        dhash_int = (dhash_int << 1) | int(bit)

    return f"{phash_int:016x}", f"{dhash_int:016x}"


def hamming_distance(hex_a: str, hex_b: str) -> int:
    if not hex_a or not hex_b or len(hex_a) != len(hex_b):
        return 64
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def inspect_file_identity(file_bytes: bytes, filename: str, declared_mime: str = "") -> Dict[str, Any]:
    sha256 = compute_sha256(file_bytes)
    detected_mime = detect_magic_mime(file_bytes)
    ext = Path(filename).suffix.lower()
    expected_mime = EXT_TO_MIME.get(ext, "")

    extension_spoofed = bool(
        expected_mime and detected_mime != "application/octet-stream" and expected_mime != detected_mime
    )
    phash_hex = ""
    dhash_hex = ""

    if detected_mime.startswith("image/"):
        arr = np.frombuffer(file_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            try:
                with Image.open(io.BytesIO(file_bytes)) as pil_img:
                    img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
            except Exception:
                img = None
        if img is not None and img.size > 0:
            phash_hex, dhash_hex = compute_perceptual_hashes(img)

    alerts = []
    if extension_spoofed:
        alerts.append({
            "code": "EXT-SPOOF",
            "severity": "high",
            "message_fa": f"مغایرت پسوند فایل ({ext}) با ساختار واقعی بایت‌ها ({detected_mime}) شناسایی شد.",
        })

    return {
        "sha256": sha256,
        "phash": phash_hex,
        "dhash": dhash_hex,
        "detected_mime": detected_mime,
        "declared_mime": declared_mime,
        "extension_spoofed": extension_spoofed,
        "alerts": alerts,
    }
