"""Layer 0.4 — Structural PDF Forensics (pikepdf primary, pypdf + raw stream fallback)."""
import io
import re
from typing import Any, Dict, List

PDF_EDITORS = (
    "photoshop", "acrobat", "ilovepdf", "smallpdf", "sejda", "foxit",
    "canva", "nitro", "pdfelement", "wps", "libreoffice", "word", "picsart",
)

# Detects white filled rectangles in PDF content streams:
# e.g. "1 1 1 rg ... x y w h re f" or "1 1 1 rg ... re f*" or "1 g ... re f"
WHITE_RECT_PATTERN = re.compile(
    rb"(?:1(?:\.0+)?\s+1(?:\.0+)?\s+1(?:\.0+)?\s+rg|1(?:\.0+)?\s+g|0\s+0\s+0\s+0\s+k)"
    rb"[\s\S]{0,160}?\bre\b[\s\S]{0,40}?\b(?:f\*?|F|B\*?)(?=\s|$)"
)


def _scan_stream_for_white_overlay(stream_bytes: bytes) -> int:
    if not stream_bytes:
        return 0
    return len(WHITE_RECT_PATTERN.findall(stream_bytes))


def _audit_with_pikepdf(file_bytes: bytes) -> Dict[str, Any]:
    import pikepdf  # type: ignore

    info: Dict[str, Any] = {
        "engine": "pikepdf",
        "page_count": 0,
        "fonts": [],
        "image_count": 0,
        "white_overlay_hits": 0,
    }
    with pikepdf.open(io.BytesIO(file_bytes)) as pdf:
        info["page_count"] = len(pdf.pages)
        info["docinfo"] = {str(k).lstrip("/"): str(v)[:200] for k, v in pdf.docinfo.items()}
        fonts_set = set()
        pages_with_text = 0
        pages_with_images = 0

        for page in pdf.pages:
            res = page.get("/Resources", {})
            if "/Font" in res:
                pages_with_text += 1
                for _, fobj in res["/Font"].items():
                    try:
                        bf = str(fobj.get("/BaseFont", "")).lstrip("/")
                        if bf:
                            fonts_set.add(bf)
                    except Exception:
                        pass
            if "/XObject" in res:
                for _, xobj in res["/XObject"].items():
                    try:
                        if str(xobj.get("/Subtype", "")) == "/Image":
                            info["image_count"] += 1
                            pages_with_images += 1
                    except Exception:
                        pass
            contents = page.get("/Contents")
            if contents is not None:
                streams = contents if isinstance(contents, pikepdf.Array) else [contents]
                for st in streams:
                    try:
                        info["white_overlay_hits"] += _scan_stream_for_white_overlay(st.read_bytes())
                    except Exception:
                        pass

        info["fonts"] = sorted(fonts_set)[:30]
        info["hybrid_vector_over_scan"] = bool(pages_with_text > 0 and pages_with_images > 0)
    return info


def _audit_with_pypdf(file_bytes: bytes) -> Dict[str, Any]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(file_bytes))
    docinfo = {}
    if reader.metadata:
        for k, v in reader.metadata.items():
            docinfo[str(k).lstrip("/")] = str(v)[:200]

    fonts_set = set()
    image_count = 0
    white_overlay_hits = 0
    pages_with_text = 0
    pages_with_images = 0

    for page in reader.pages:
        if (page.extract_text() or "").strip():
            pages_with_text += 1
        resources = page.get("/Resources")
        if resources and "/Font" in resources:
            try:
                for _, fref in resources["/Font"].get_object().items():
                    bf = str(fref.get_object().get("/BaseFont", "")).lstrip("/")
                    if bf:
                        fonts_set.add(bf)
            except Exception:
                pass
        if resources and "/XObject" in resources:
            try:
                for _, xref in resources["/XObject"].get_object().items():
                    if str(xref.get_object().get("/Subtype", "")) == "/Image":
                        image_count += 1
                        pages_with_images += 1
            except Exception:
                pass
        try:
            content = page.get_contents()
            if content is not None:
                white_overlay_hits += _scan_stream_for_white_overlay(content.get_data())
        except Exception:
            pass

    return {
        "engine": "pypdf",
        "page_count": len(reader.pages),
        "docinfo": docinfo,
        "fonts": sorted(fonts_set)[:30],
        "image_count": image_count,
        "white_overlay_hits": white_overlay_hits,
        "hybrid_vector_over_scan": bool(pages_with_text > 0 and pages_with_images > 0),
    }


def run_pdf_audit(file_bytes: bytes) -> Dict[str, Any]:
    if not file_bytes[:8].startswith(b"%PDF-"):
        return {"is_pdf": False, "alerts": []}

    eof_count = len(re.findall(rb"%%EOF", file_bytes))
    startxref_count = len(re.findall(rb"startxref", file_bytes))
    incremental_updates = max(0, min(eof_count, startxref_count) - 1)

    try:
        parsed = _audit_with_pikepdf(file_bytes)
    except Exception:
        try:
            parsed = _audit_with_pypdf(file_bytes)
        except Exception as exc:
            parsed = {
                "engine": "raw_only",
                "error": str(exc),
                "docinfo": {},
                "white_overlay_hits": _scan_stream_for_white_overlay(file_bytes),
                "hybrid_vector_over_scan": False,
            }

    docinfo = parsed.get("docinfo", {})
    creator = str(docinfo.get("Creator", ""))
    producer = str(docinfo.get("Producer", ""))
    creation_date = str(docinfo.get("CreationDate", ""))
    mod_date = str(docinfo.get("ModDate", ""))
    detected_editors = [ed for ed in PDF_EDITORS if ed in f"{creator} {producer}".lower()]

    alerts: List[Dict[str, Any]] = []
    if incremental_updates >= 1:
        alerts.append({
            "code": "PDF-INCREMENTAL-UPDATE",
            "severity": "high",
            "message_fa": f"فایل PDF دارای {incremental_updates} بازنویسی افزایشی (Incremental Update) است؛ احتمال ویرایش پس از صدور.",
        })
    if parsed.get("white_overlay_hits", 0) > 0:
        alerts.append({
            "code": "PDF-WHITE-OVERLAY",
            "severity": "critical",
            "message_fa": f"در Content Stream فایل PDF تعداد {parsed['white_overlay_hits']} مستطیل سفید پوشاننده (احتمال مخفی‌سازی متن اصلی) شناسایی شد.",
        })
    if parsed.get("hybrid_vector_over_scan"):
        alerts.append({
            "code": "PDF-HYBRID-OVERLAY",
            "severity": "high",
            "message_fa": "سند PDF ترکیبی است (متن برداری روی تصویر اسکن‌شده)؛ نیازمند بررسی جهت اطمینان از عدم درج متن جعلی.",
        })
    if detected_editors:
        alerts.append({
            "code": "PDF-EDITOR-META",
            "severity": "medium",
            "message_fa": f"ابزار ویرایش/تبدیل در متادیتای PDF شناسایی شد: {', '.join(detected_editors[:4])}.",
        })
    if creation_date and mod_date and creation_date != mod_date:
        alerts.append({
            "code": "PDF-DATE-MISMATCH",
            "severity": "medium",
            "message_fa": "تاریخ ویرایش PDF (ModDate) با تاریخ ایجاد اولیه (CreationDate) متفاوت است.",
        })

    return {
        "is_pdf": True,
        "eof_count": eof_count,
        "incremental_updates": incremental_updates,
        "detected_editors": detected_editors,
        **parsed,
        "alerts": alerts,
    }
