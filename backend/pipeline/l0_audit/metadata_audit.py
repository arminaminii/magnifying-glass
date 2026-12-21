"""Layer 0.2 — EXIF/XMP/IPTC/MakerNotes Audit (ExifTool + PIL/XMP Fallback) & C2PA Check."""
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List
from PIL import ExifTags, Image

KNOWN_EDITORS = (
    "photoshop", "adobe", "picsart", "gimp", "pixlr", "snapseed", "lightroom",
    "canva", "illustrator", "corel", "paint.net", "affinity", "pixelmator",
    "ilovepdf", "smallpdf", "sejda", "foxit", "acrobat", "wps", "camscanner",
    "remini", "meitu", "facetune", "inshot", "polish", "fotor",
)


def _run_exiftool(file_bytes: bytes, suffix: str = ".bin") -> Dict[str, Any]:
    exiftool_bin = shutil.which("exiftool")
    if not exiftool_bin:
        return {}
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
            tf.write(file_bytes)
            tmp_path = tf.name
        proc = subprocess.run(
            [exiftool_bin, "-json", "-G1", "-a", "-u", "-n", tmp_path],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parsed = json.loads(proc.stdout)
            if isinstance(parsed, list) and parsed:
                return parsed[0]
    except Exception:
        pass
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
    return {}


def _extract_pil_exif(file_bytes: bytes) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            exif = img.getexif()
            if exif:
                for tag_id, val in exif.items():
                    name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    meta[str(name)] = str(val)[:300]
            for k in ("Software", "software", "Creator", "Comment", "comment"):
                if k in img.info:
                    meta[f"info:{k}"] = str(img.info[k])[:300]
            meta["has_icc_profile"] = "icc_profile" in img.info
    except Exception:
        pass
    return meta


def _extract_xmp_clues(file_bytes: bytes) -> Dict[str, Any]:
    start = file_bytes.find(b"<x:xmpmeta")
    if start == -1:
        start = file_bytes.find(b"<?xpacket")
    if start == -1:
        return {"has_xmp": False}
    end = file_bytes.find(b"</x:xmpmeta>", start)
    chunk = file_bytes[start : (end + 12 if end != -1 else start + 65536)]
    text = chunk.decode("utf-8", errors="ignore")

    creator_tools = re.findall(r"CreatorTool[^>]*>([^<]+)<", text)
    creator_tools += re.findall(r'CreatorTool="([^"]+)"', text)
    ancestors = re.findall(r"DocumentAncestors", text)
    history_events = re.findall(r'stEvt:action="([^"]+)"', text)
    history_events += re.findall(r"stEvt:action>([^<]+)<", text)
    software_agents = re.findall(r'stEvt:softwareAgent="([^"]+)"', text)
    software_agents += re.findall(r"stEvt:softwareAgent>([^<]+)<", text)

    return {
        "has_xmp": True,
        "creator_tools": list(dict.fromkeys([c.strip() for c in creator_tools if c.strip()])),
        "has_document_ancestors": bool(ancestors),
        "history_actions": list(dict.fromkeys([h.strip() for h in history_events if h.strip()]))[:15],
        "software_agents": list(dict.fromkeys([s.strip() for s in software_agents if s.strip()]))[:10],
    }


def _detect_c2pa(file_bytes: bytes) -> bool:
    return (b"c2pa" in file_bytes and b"jumb" in file_bytes) or b"urn:uuid:c2pa" in file_bytes


def run_metadata_audit(file_bytes: bytes, detected_mime: str, suffix: str = ".bin") -> Dict[str, Any]:
    exiftool_data = _run_exiftool(file_bytes, suffix=suffix)
    pil_exif = _extract_pil_exif(file_bytes) if detected_mime.startswith("image/") else {}
    xmp = _extract_xmp_clues(file_bytes)
    has_c2pa = _detect_c2pa(file_bytes)

    parts: List[str] = []
    for k, v in {**pil_exif, **exiftool_data}.items():
        if any(tok in k.lower() for tok in ("software", "creator", "producer", "history", "comment", "make", "model")):
            parts.append(f"{k}={v}")
    parts.extend(xmp.get("creator_tools", []))
    parts.extend(xmp.get("software_agents", []))
    blob = " | ".join(parts).lower()

    detected_editors = [ed for ed in KNOWN_EDITORS if ed in blob]
    has_camera_make = any(k.lower().endswith(("make", "model")) for k in {**pil_exif, **exiftool_data})
    stripped_exif = detected_mime == "image/jpeg" and not pil_exif and not exiftool_data

    alerts: List[Dict[str, Any]] = []
    if detected_editors:
        alerts.append({
            "code": "EXIF-EDITOR-DETECTED",
            "severity": "high",
            "message_fa": f"ردپای نرم‌افزار ویرایش در متادیتا شناسایی شد: {', '.join(detected_editors[:5])}.",
        })
    if xmp.get("has_document_ancestors"):
        alerts.append({
            "code": "XMP-ANCESTORS",
            "severity": "medium",
            "message_fa": "برچسب photoshop:DocumentAncestors در XMP وجود دارد (نشانه ویرایش یا ترکیب از فایل دیگر).",
        })
    if xmp.get("history_actions"):
        alerts.append({
            "code": "XMP-EDIT-HISTORY",
            "severity": "medium",
            "message_fa": f"تاریخچه ویرایش XMP ثبت شده است ({', '.join(xmp['history_actions'][:4])}).",
        })
    if stripped_exif:
        alerts.append({
            "code": "EXIF-MISSING",
            "severity": "info",
            "message_fa": "فایل JPEG فاقد متادیتای EXIF دوربین است (رایج در ویرایشگرهای موبایل/وب یا پیام‌رسان‌ها).",
        })
    if has_c2pa:
        alerts.append({
            "code": "C2PA-PRESENT",
            "severity": "info",
            "message_fa": "امضای اصالت C2PA / Content Credentials در ساختار فایل وجود دارد.",
        })

    return {
        "exiftool_used": bool(exiftool_data),
        "detected_editors": detected_editors,
        "has_camera_make": has_camera_make,
        "stripped_exif": stripped_exif,
        "has_c2pa": has_c2pa,
        "xmp": xmp,
        "exif_summary": {k: str(v)[:120] for k, v in list(pil_exif.items())[:15]},
        "alerts": alerts,
    }
