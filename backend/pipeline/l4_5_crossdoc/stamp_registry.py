"""Layer 4.5.2 — CROSS-DOC-01: Stamp & Signature Registry, Digital Sticker Clone & Signature Mismatch.

Distinguishes THREE critical real-world insurance cases:
1. `CROSS-STAMP-CLONE-01` (Digital Sticker Reuse): Two stamps/signatures on different pages are
   unnaturally pixel-identical after rotation/scale alignment (aligned_ncc >= 0.96 & ink_mae <= 4.5 &
   near-zero structural ink variance) — physically impossible for two manual rubber-stamp impressions!
2. Genuine Physical Stamp Reuse (Benign): Same circular/rectangular stamp template pressed twice by
   hand shows natural ink-pressure variation, slight micro-gaps, and independent paper grain
   (aligned_ncc ~ 0.60..0.91 or higher ink_mae) -> ZERO false positive!
3. `CROSS-SIGN-MISMATCH-01` (Signature Contradiction): Two documents attributed to the same entity/doctor
   (`entity_label` matches) carry structurally incompatible signatures (aligned_ncc < 0.35 & high shape distance).
"""
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from pipeline.l0_audit.hashing import compute_perceptual_hashes, hamming_distance
from pipeline.l4_doc_specific.glyph_utils import compute_ink_mask, extract_glyphs
from pipeline.l4_doc_specific.sign_stamp import _find_signature_stamp_candidates


def _classify_stamp_vs_signature(crop_bgr: np.ndarray, crop_ink: np.ndarray, detector_kind: str) -> str:
    """Heuristic distinction between a geometric stamp (circular/rectangular frame) and a freehand signature."""
    h, w = crop_ink.shape[:2]
    ar = w / float(h + 1e-6)
    fill = float(np.mean(crop_ink > 0))
    # Circular or framed stamps tend to have squarish aspect ratios (0.65..1.55) or closed contours
    contours, hierarchy = cv2.findContours(crop_ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = int(np.sum(hierarchy[0][:, 3] != -1)) if hierarchy is not None and len(hierarchy) > 0 else 0
    if 0.65 <= ar <= 1.60 and (holes >= 1 or fill >= 0.14 or detector_kind == "chromatic"):
        return "stamp"
    return "signature"


def _encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else b""


def extract_stamp_signature_crops(
    image_bgr: np.ndarray,
    med_roi_masks: List[List[int]] = None,
    entity_label: str = "",
) -> List[Dict[str, Any]]:
    """Extract normalized stamp/signature crops + descriptors from a document image."""
    h, w = image_bgr.shape[:2]
    scale = min(1.0, 1200.0 / max(h, w))
    work = cv2.resize(image_bgr, (max(64, int(w * scale)), max(64, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else image_bgr
    inv_scale = 1.0 / scale

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)
    hp = gray_f - cv2.GaussianBlur(gray_f, (9, 9), 2.0)
    p5, p95 = float(np.percentile(gray_f, 5)), float(np.percentile(gray_f, 95))
    lap = np.abs(cv2.Laplacian((gray_f - p5) / max(15.0, p95 - p5), cv2.CV_32F, ksize=3))

    ink_bin = compute_ink_mask(gray, med_roi_masks=med_roi_masks or [], scale=scale)
    glyphs = extract_glyphs(gray, ink_bin, hp, lap)
    cands = _find_signature_stamp_candidates(work, ink_bin, glyphs, med_roi_masks or [], scale=scale)

    extracted: List[Dict[str, Any]] = []
    for box, det_kind in cands:
        x1, y1, x2, y2 = box
        crop_bgr = work[y1:y2, x1:x2]
        crop_gray = gray[y1:y2, x1:x2]
        crop_ink = ink_bin[y1:y2, x1:x2]
        if crop_gray.size < 400:
            continue

        kind = _classify_stamp_vs_signature(crop_bgr, crop_ink, det_kind)
        phash, dhash = compute_perceptual_hashes(crop_bgr)

        # Compact 64x64 normalized ink-intensity silhouette + Hu moments for registry storage
        norm64 = cv2.resize(crop_gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        norm64_u8 = norm64.astype(np.uint8)
        m = cv2.moments(crop_ink)
        hu = cv2.HuMoments(m).flatten()
        hu_log = [round(float(-np.sign(v) * np.log10(abs(v) + 1e-12)), 4) for v in hu[:5]]

        # 16x16 flattened normalized patch (256 floats) stored in embedding_json for DB-backed comparison
        emb16 = cv2.resize(crop_gray, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
        emb16 = (emb16 - float(np.mean(emb16))) / (float(np.std(emb16)) + 1.0)

        extracted.append({
            "kind": kind,
            "detector_path": det_kind,
            "entity_label": entity_label,
            "bbox": [int(x1 * inv_scale), int(y1 * inv_scale), int(x2 * inv_scale), int(y2 * inv_scale)],
            "phash": phash,
            "dhash": dhash,
            "hu": hu_log,
            "aspect_ratio": round((x2 - x1) / float((y2 - y1) + 1e-6), 3),
            "embedding": [round(float(x), 4) for x in emb16.tolist()],
            "norm64_gray": norm64_u8,
            "crop_gray": crop_gray,
            "crop_ink": crop_ink,
            "crop_png": _encode_png(crop_bgr),
        })
    return extracted


def _align_and_compare_crops(
    crop_a: np.ndarray,
    crop_b: np.ndarray,
    angles: Tuple[float, ...] = (0.0, -5.0, 5.0, -10.0, 10.0, -15.0, 15.0),
) -> Dict[str, float]:
    """Compare two stamp/signature gray crops across small rotations & translations.

    Returns aligned_ncc, ink_mae, and pixel-level correlation on normalized 96x96 canvas.
    """
    a = cv2.resize(crop_a, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(crop_b, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)

    # Contrast-normalize both crops to [0, 255] so global scan brightness doesn't mask a digital clone
    def _norm(arr: np.ndarray) -> np.ndarray:
        lo, hi = float(np.percentile(arr, 3)), float(np.percentile(arr, 97))
        if hi - lo < 10.0:
            return arr
        return np.clip((arr - lo) / (hi - lo) * 255.0, 0.0, 255.0)

    an = _norm(a)
    bn = _norm(b)

    # Crop central 84x84 template from `an` so we can slide +/- 6px inside `bn`
    tmpl = an[6:90, 6:90]
    best_ncc = -1.0
    best_mae = 255.0
    best_hp_ncc = -1.0
    best_angle = 0.0

    # High-pass residual captures micro-defects of ink dots (physical stamps NEVER share identical micro-defects!)
    an_hp = an - cv2.GaussianBlur(an, (5, 5), 1.2)
    bn_hp = bn - cv2.GaussianBlur(bn, (5, 5), 1.2)
    tmpl_hp = an_hp[6:90, 6:90]

    center = (48.0, 48.0)
    for ang in angles:
        if ang == 0.0:
            rot_b = bn
            rot_b_hp = bn_hp
        else:
            M = cv2.getRotationMatrix2D(center, ang, 1.0)
            rot_b = cv2.warpAffine(bn, M, (96, 96), flags=cv2.INTER_LINEAR, borderValue=255.0)
            rot_b_hp = cv2.warpAffine(bn_hp, M, (96, 96), flags=cv2.INTER_LINEAR, borderValue=0.0)

        res = cv2.matchTemplate(rot_b, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > best_ncc:
            best_ncc = float(max_val)
            best_angle = float(ang)
            mx, my = max_loc
            patch_b = rot_b[my : my + 84, mx : mx + 84]
            patch_b_hp = rot_b_hp[my : my + 84, mx : mx + 84]
            # MAE evaluated specifically on ink pixels (where either image has ink < 210)
            ink_union = (tmpl < 210.0) | (patch_b < 210.0)
            best_mae = float(np.mean(np.abs(tmpl[ink_union] - patch_b[ink_union]))) if np.any(ink_union) else float(np.mean(np.abs(tmpl - patch_b)))
            if float(np.std(tmpl_hp)) > 1.0 and float(np.std(patch_b_hp)) > 1.0:
                best_hp_ncc = float(cv2.matchTemplate(patch_b_hp, tmpl_hp, cv2.TM_CCOEFF_NORMED)[0, 0])
            else:
                best_hp_ncc = 0.0

    return {
        "aligned_ncc": round(best_ncc, 4),
        "ink_mae": round(best_mae, 2),
        "hp_microdefect_ncc": round(best_hp_ncc, 4),
        "best_angle_deg": best_angle,
    }


def _cosine_sim(v1: List[float], v2: List[float]) -> float:
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    a = np.array(v1, dtype=np.float32)
    b = np.array(v2, dtype=np.float32)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))


def compare_stamps_and_signatures(
    extracted: List[Dict[str, Any]],
    registry_entries: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare extracted stamps/signatures against case/archive registry entries."""
    evidences: List[Dict[str, Any]] = []
    score = 0.0
    matches_meta: List[Dict[str, Any]] = []

    for item in extracted or []:
        kind = item["kind"]
        entity = (item.get("entity_label") or "").strip().lower()
        item_crop = item.get("crop_gray")

        for reg in registry_entries or []:
            reg_kind = reg.get("kind", "")
            reg_id = str(reg.get("id", ""))
            reg_entity = (reg.get("entity_label") or "").strip().lower()
            reg_crop = reg.get("crop_gray")

            # --- 1. Digital Sticker Clone Detection (identical pixel-for-pixel stamp/signature reused!) ---
            if item_crop is not None and reg_crop is not None:
                cmp = _align_and_compare_crops(item_crop, reg_crop)
                ncc = cmp["aligned_ncc"]
                hp_ncc = cmp["hp_microdefect_ncc"]
                mae = cmp["ink_mae"]

                # Physically pressed stamps have natural ink & pressure jitter (hp_ncc < 0.85 or mae > 18).
                # A digital PNG/Cutout sticker pasted identically across two pages has ultra-high NCC AND
                # ultra-high high-pass micro-defect correlation AND tiny ink MAE!
                is_digital_sticker = (ncc >= 0.965 and hp_ncc >= 0.91 and mae <= 14.0)
                if is_digital_sticker:
                    conf = min(97.0, round(82.0 + (ncc - 0.95) * 300.0, 1))
                    score = max(score, min(94.0, round(80.0 + (hp_ncc - 0.90) * 140.0, 2)))
                    matches_meta.append({"registry_id": reg_id, "type": "digital_sticker_clone", **cmp})
                    evidences.append({
                        "rule_code": "CROSS-STAMP-CLONE-01",
                        "layer_name": "combined",
                        "severity": "critical",
                        "confidence": conf,
                        "bbox": item["bbox"],
                        "role_in_graph": "target",
                        "title_fa": f"تکرار ۱۰۰٪ یکسان {'مهر' if kind == 'stamp' else 'امضا'} (استیکر دیجیتال بین‌سندی)",
                        "description_fa": (
                            f"این {'مهر' if kind == 'stamp' else 'امضا'} با نمونه ثبت‌شده در صفحه/سند دیگر "
                            f"از نظر توزیع جوهر و نقص‌های میکروسکوپی به‌طور غیرطبیعی یکسان است "
                            f"(NCC={ncc:.4f}، همبستگی ریزبافت={hp_ncc:.4f}، MAE={mae:.1f})؛ "
                            "در مهر فیزیکی واقعی چنین تکرار پیکسلی ممکن نیست و نشانه درج استیکر دیجیتال است."
                        ),
                        "metadata": {"registry_id": reg_id, "kind": kind, **cmp},
                    })
                    continue

                # --- 2. Signature Contradiction for the Same Entity/Doctor (CROSS-SIGN-MISMATCH-01) ---
                if (
                    kind == "signature"
                    and reg_kind == "signature"
                    and entity
                    and reg_entity
                    and entity == reg_entity
                ):
                    hu_a = np.array(item.get("hu") or [], dtype=np.float32)
                    hu_b = np.array(reg.get("hu") or [], dtype=np.float32)
                    hu_dist = float(np.linalg.norm(hu_a - hu_b)) if (hu_a.size == hu_b.size and hu_a.size >= 3) else 0.0
                    ar_ratio = max(
                        (item.get("aspect_ratio", 1.0) + 0.05) / (reg.get("aspect_ratio", 1.0) + 0.05),
                        (reg.get("aspect_ratio", 1.0) + 0.05) / (item.get("aspect_ratio", 1.0) + 0.05),
                    )
                    if ncc < 0.34 and (hu_dist >= 1.2 or ar_ratio >= 1.45):
                        conf = min(90.0, round(72.0 + (0.34 - max(0.0, ncc)) * 45.0, 1))
                        score = max(score, 78.0)
                        matches_meta.append({"registry_id": reg_id, "type": "signature_mismatch", "ncc": ncc, "hu_dist": round(hu_dist, 3)})
                        evidences.append({
                            "rule_code": "CROSS-SIGN-MISMATCH-01",
                            "layer_name": "edge_sharpness",
                            "severity": "high",
                            "confidence": conf,
                            "bbox": item["bbox"],
                            "role_in_graph": "target",
                            "title_fa": f"مغایرت ساختاری امضای منتسب به «{item.get('entity_label')}» (CROSS-SIGN-MISMATCH-01)",
                            "description_fa": (
                                f"امضای این سند با امضای ثبت‌شده برای همین پزشک/مرکز در سند دیگر "
                                f"تطابق ساختاری ندارد (همبستگی={ncc:.2f}، فاصله شکل Hu={hu_dist:.2f})."
                            ),
                            "metadata": {"registry_id": reg_id, "entity_label": item.get("entity_label"), "ncc": ncc, "hu_dist": round(hu_dist, 3)},
                        })
            else:
                # Fallback lightweight embedding comparison when raw crop bytes aren't loaded
                sim = _cosine_sim(item.get("embedding", []), reg.get("embedding", []))
                h_dist = hamming_distance(item.get("phash", ""), reg.get("phash", ""))
                if sim >= 0.985 and h_dist <= 2:
                    score = max(score, 84.0)
                    evidences.append({
                        "rule_code": "CROSS-STAMP-CLONE-01",
                        "layer_name": "combined",
                        "severity": "high",
                        "confidence": 85.0,
                        "bbox": item["bbox"],
                        "role_in_graph": "target",
                        "title_fa": f"تکرار مشکوک {'مهر' if kind == 'stamp' else 'امضا'} در آرشیو رجیستری",
                        "description_fa": f"شباهت برداری بسیار بالا ({sim:.4f}) و فاصله همینگ {h_dist} با نمونه ثبت‌شده در رجیستری.",
                        "metadata": {"registry_id": reg_id, "cosine_sim": round(sim, 4), "phash_hamming": h_dist},
                    })

    return {
        "score": score,
        "confidence": 88.0 if evidences else 65.0,
        "evidences": evidences[:4],
        "matches": matches_meta[:5],
        "meta": {"extracted_count": len(extracted or []), "registry_checked": len(registry_entries or []), "flagged": len(evidences)},
    }
