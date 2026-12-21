"""Layer 4.5 — Cross-Document Intelligence & Stamp/Signature Registry Orchestrator (Phase 4B — v0.5)."""
import io
from typing import Any, Dict, List
import cv2
import numpy as np
from PIL import Image
from .duplicate_crop import extract_page_visual_signature, run_duplicate_and_crop_check, serialize_signature_npz
from .phase8_hook import evaluate_phase8_hook
from .presence_check import run_auth_presence_check
from .stamp_registry import compare_stamps_and_signatures, extract_stamp_signature_crops


def _decode_bgr(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is not None:
        return img
    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
        return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)


def run_l4_5_crossdoc(
    raw_bytes: bytes,
    med_roi_masks: List[List[int]] = None,
    peer_signatures: List[Dict[str, Any]] = None,
    registry_entries: List[Dict[str, Any]] = None,
    entity_label: str = "",
    require_stamp_or_signature: bool = False,
    enable_phase8_hook: bool = False,
    phase8_payload: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """Execute Layer 4.5 (Duplicate/Crop + Stamp/Signature Registry + Auth Presence + Phase 8 Hook)."""
    img_bgr = _decode_bgr(raw_bytes)
    query_sig = extract_page_visual_signature(img_bgr)
    dup_res = run_duplicate_and_crop_check(query_sig, peer_signatures or [])

    extracted_stamps = extract_stamp_signature_crops(
        img_bgr,
        med_roi_masks=med_roi_masks or [],
        entity_label=entity_label,
    )
    reg_res = compare_stamps_and_signatures(extracted_stamps, registry_entries or [])

    # Check if page has non-trivial content before evaluating auth presence
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    ink_ratio = float(np.mean(gray < max(40.0, float(np.median(gray)) - 30.0)))
    pres_res = run_auth_presence_check(
        extracted_stamps,
        has_substantial_text=(ink_ratio >= 0.008),
        require_stamp_or_signature=require_stamp_or_signature,
    )
    p8_res = evaluate_phase8_hook(enabled=enable_phase8_hook, payload=phase8_payload)

    evidences: List[Dict[str, Any]] = []
    evidences.extend(reg_res["evidences"])
    evidences.extend(dup_res["evidences"])
    evidences.extend(pres_res["evidences"])
    evidences.extend(p8_res.get("evidences") or [])

    sub_scores = [reg_res["score"], dup_res["score"], pres_res["score"], float(p8_res.get("score", 0.0))]
    active = sorted([s for s in sub_scores if s > 0], reverse=True)
    if not active:
        final_score = 0.0
    else:
        final_score = active[0]
        for extra in active[1:]:
            if extra >= 25.0:
                final_score = min(98.0, final_score + 0.16 * extra)
        final_score = round(final_score, 2)

    confidence = round(float(np.mean([reg_res["confidence"], dup_res["confidence"], pres_res["confidence"]])), 2)
    if reg_res["evidences"] or dup_res["evidences"]:
        confidence = min(95.0, round(confidence + 10.0, 2))

    return {
        "layer": "l4_5_crossdoc",
        "score": final_score,
        "confidence": confidence,
        "evidences": evidences,
        "page_signature": {
            "phash": query_sig["phash"],
            "dhash": query_sig["dhash"],
            "algo": query_sig["algo"],
            "bow_vec": query_sig["bow_vec"],
            "npz_bytes": serialize_signature_npz(query_sig),
        },
        "extracted_stamps_signatures": extracted_stamps,
        "meta": {
            "version": "0.7.0",
            "duplicate_crop": dup_res["meta"],
            "stamp_registry": reg_res["meta"],
            "presence_check": pres_res["meta"],
            "phase8_hook": p8_res,
        },
    }
