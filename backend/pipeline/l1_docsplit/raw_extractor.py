"""Layer 1.1 — Raw Master Lock & Lossless PDF Page Rendering (pypdfium2)."""
import io
from typing import Any, Dict, List
import cv2
import numpy as np
from PIL import Image


def decode_raw_image(file_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is not None:
        return img
    with Image.open(io.BytesIO(file_bytes)) as pil_img:
        return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)


def encode_lossless_png(image_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("Failed to encode lossless PNG")
    return buf.tobytes()


def extract_raw_pages(
    file_bytes: bytes,
    detected_mime: str,
    pdf_render_dpi: int = 200,
    max_pdf_pages: int = 30,
) -> List[Dict[str, Any]]:
    """Extract raw master pages without destructive resizing or dewarping."""
    if detected_mime == "application/pdf":
        import pypdfium2 as pdfium

        pages: List[Dict[str, Any]] = []
        pdf = pdfium.PdfDocument(file_bytes)
        try:
            scale = pdf_render_dpi / 72.0
            total = min(len(pdf), max_pdf_pages)
            for idx in range(total):
                page = pdf[idx]
                try:
                    bitmap = page.render(scale=scale)
                    pil_img = bitmap.to_pil().convert("RGB")
                    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                    raw_png = encode_lossless_png(img_bgr)
                    h, w = img_bgr.shape[:2]
                    pages.append({
                        "page_index": idx + 1,
                        "width": w,
                        "height": h,
                        "image_bgr": img_bgr,
                        "raw_bytes": raw_png,
                        "content_type": "image/png",
                        "source_is_pdf": True,
                    })
                finally:
                    page.close()
        finally:
            pdf.close()
        return pages

    img_bgr = decode_raw_image(file_bytes)
    h, w = img_bgr.shape[:2]
    return [{
        "page_index": 1,
        "width": w,
        "height": h,
        "image_bgr": img_bgr,
        "raw_bytes": file_bytes,  # Strictly untouched original bytes!
        "content_type": detected_mime or "application/octet-stream",
        "source_is_pdf": False,
    }]
