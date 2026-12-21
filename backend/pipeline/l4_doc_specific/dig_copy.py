"""Layer 4.1 — DIG-COPY: Fast, Halo-Free In-Document Digit Copy Detection (100% No-OCR).

Uses cKDTree shape pre-filtering (< 30ms) + halo-free 3x3 median noise residual on pure
non-ink background ring pixels (3..7px outside ink strokes).
- Naturally repeated printed digits have identical shape, but ZERO correlation in their
  pure-background sensor noise ring (ring_noise_ncc ~ 0.0).
- A digitally cut-and-pasted digit carries its surrounding noisy paper ring (ring_noise_ncc >= 0.68)
  OR exact pixel-level identity paired with a clear baseline jump.
"""
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np
from scipy.spatial import cKDTree


def _align_and_verify_ring(
    gray: np.ndarray,
    noise_res: np.ndarray,
    bg_clean_mask: np.ndarray,
    g1: Dict[str, Any],
    g2: Dict[str, Any],
    pad: int = 7,
) -> Tuple[float, float, float, int]:
    """Return (glyph_ncc, pure_bg_ring_noise_ncc, glyph_mae, ring_px_count)."""
    h, w = gray.shape[:2]
    x1, y1, x1b, y1b = g1["bbox"]
    x2, y2, x2b, y2b = g2["bbox"]

    cw = max(x1b - x1, x2b - x2) + 2 * pad
    ch = max(y1b - y1, y2b - y2) + 2 * pad
    if cw < 16 or ch < 16:
        return 0.0, 0.0, 255.0, 0

    def _crop(arr: np.ndarray, cx: float, cy: float) -> np.ndarray:
        rx1 = int(round(cx - cw / 2.0))
        ry1 = int(round(cy - ch / 2.0))
        if rx1 < 0 or ry1 < 0 or rx1 + cw > w or ry1 + ch > h:
            return np.empty((0, 0), dtype=arr.dtype)
        return arr[ry1 : ry1 + ch, rx1 : rx1 + cw]

    # Inner glyph template (tight + 1px) for fast exact alignment via matchTemplate
    gx1, gy1 = max(0, x1 - 1), max(0, y1 - 1)
    gx2, gy2 = min(w, x1b + 1), min(h, y1b + 1)
    tmpl = gray[gy1:gy2, gx1:gx2]
    th, tw = tmpl.shape[:2]
    if th < 6 or tw < 4 or float(np.std(tmpl)) < 6.0:
        return 0.0, 0.0, 255.0, 0

    # Search +/- 3px around g2's bounding box
    sr = 3
    sx1, sy1 = max(0, x2 - 1 - sr), max(0, y2 - 1 - sr)
    sx2, sy2 = min(w, x2b + 1 + sr), min(h, y2b + 1 + sr)
    if (sy2 - sy1) < th or (sx2 - sx1) < tw:
        return 0.0, 0.0, 255.0, 0

    res = cv2.matchTemplate(gray[sy1:sy2, sx1:sx2], tmpl, cv2.TM_CCOEFF_NORMED)
    _, best_ncc, _, max_loc = cv2.minMaxLoc(res)
    if best_ncc < 0.93:
        return float(best_ncc), 0.0, 255.0, 0

    # Exact aligned top-left of g2 matching (gx1, gy1)
    ax2 = sx1 + max_loc[0]
    ay2 = sy1 + max_loc[1]
    aligned_g2 = gray[ay2 : ay2 + th, ax2 : ax2 + tw]
    glyph_mae = float(np.mean(np.abs(tmpl - aligned_g2)))
    if glyph_mae > 7.5:
        return float(best_ncc), 0.0, glyph_mae, 0

    # Now compare PURE background pixels (bg_clean_mask == True, zero ink halo!) in the padded ring
    p1_x1, p1_y1 = gx1 - pad, gy1 - pad
    p2_x1, p2_y1 = ax2 - pad, ay2 - pad
    pw, ph = tw + 2 * pad, th + 2 * pad
    if p1_x1 < 0 or p1_y1 < 0 or p1_x1 + pw > w or p1_y1 + ph > h:
        return float(best_ncc), 0.0, glyph_mae, 0
    if p2_x1 < 0 or p2_y1 < 0 or p2_x1 + pw > w or p2_y1 + ph > h:
        return float(best_ncc), 0.0, glyph_mae, 0

    bg1 = bg_clean_mask[p1_y1 : p1_y1 + ph, p1_x1 : p1_x1 + pw]
    bg2 = bg_clean_mask[p2_y1 : p2_y1 + ph, p2_x1 : p2_x1 + pw]
    both_bg = bg1 & bg2
    ring_px = int(np.sum(both_bg))
    if ring_px < 24:
        return float(best_ncc), 0.0, glyph_mae, ring_px

    r1 = noise_res[p1_y1 : p1_y1 + ph, p1_x1 : p1_x1 + pw][both_bg]
    r2 = noise_res[p2_y1 : p2_y1 + ph, p2_x1 : p2_x1 + pw][both_bg]
    s1, s2 = float(np.std(r1)), float(np.std(r2))
    if s1 < 1.2 or s2 < 1.2:
        return float(best_ncc), 0.0, glyph_mae, ring_px

    r1z = r1 - float(np.mean(r1))
    r2z = r2 - float(np.mean(r2))
    denom = float(np.linalg.norm(r1z) * np.linalg.norm(r2z)) + 1e-6
    ring_ncc = float(np.dot(r1z, r2z) / denom)
    return float(best_ncc), ring_ncc, glyph_mae, ring_px


def run_dig_copy(
    gray_u8: np.ndarray,
    ink_bin: np.ndarray,
    glyphs: List[Dict[str, Any]],
    rows: List[List[Dict[str, Any]]],
    inv_scale: float = 1.0,
) -> Dict[str, Any]:
    """Detect copied digits/characters across the document and link Source (B) -> Target (C)."""
    gray_f = gray_u8.astype(np.float32)
    # Halo-free 3x3 median residual isolates pixel-level sensor/paper noise without ink halo leakage!
    noise_res = gray_f - cv2.medianBlur(gray_u8, 3).astype(np.float32)
    # Pure non-ink background mask (at least 3px away from any ink stroke)
    bg_clean_mask = ~(cv2.dilate(ink_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0)

    baseline_dev: Dict[int, float] = {}
    for row in rows:
        if len(row) < 3:
            for g in row:
                baseline_dev[g["id"]] = 0.0
            continue
        ys = np.array([g["baseline_y"] for g in row], dtype=np.float32)
        med_y = float(np.median(ys))
        mad_y = float(np.median(np.abs(ys - med_y))) + 0.8
        for g in row:
            baseline_dev[g["id"]] = abs(g["baseline_y"] - med_y) / (1.4826 * mad_y)

    cands = [
        g for g in glyphs
        if 10 <= g["h"] <= 56 and 4 <= g["w"] <= 46 and 0.22 <= g["aspect_ratio"] <= 1.50
    ]
    if len(cands) > 260:
        cands = sorted(cands, key=lambda g: g["area"], reverse=True)[:260]

    if len(cands) < 2:
        return {"score": 0.0, "confidence": 64.0, "evidences": [], "links": [], "meta": {"digits_checked": len(cands), "digit_clones_found": 0}}

    # Build compact 36-D normalized 6x6 shape descriptors + (h, w) for instant cKDTree lookup
    feats = []
    for g in cands:
        x1, y1, x2, y2 = g["bbox"]
        crop = cv2.resize(gray_f[y1:y2, x1:x2], (6, 6), interpolation=cv2.INTER_AREA).flatten()
        crop = (crop - float(np.mean(crop))) / (float(np.std(crop)) + 1.0)
        feats.append(np.concatenate([crop, np.array([g["h"] / 20.0, g["w"] / 20.0], dtype=np.float32)]))

    fmat = np.vstack(feats).astype(np.float32)
    tree = cKDTree(fmat)
    k_q = min(10, len(cands))
    dists, idxs = tree.query(fmat, k=k_q, distance_upper_bound=2.8)

    matches = []
    seen_pairs = set()
    for i in range(len(cands)):
        g1 = cands[i]
        for kp in range(1, k_q):
            if not np.isfinite(dists[i, kp]):
                continue
            j = int(idxs[i, kp])
            if j == i or j >= len(cands):
                continue
            a, b = (i, j) if i < j else (j, i)
            if (a, b) in seen_pairs:
                continue
            seen_pairs.add((a, b))
            g2 = cands[j]
            if abs(g1["h"] - g2["h"]) > 2 or abs(g1["w"] - g2["w"]) > 2:
                continue
            if float(np.hypot(g2["cx"] - g1["cx"], g2["cy"] - g1["cy"])) < max(22.0, 1.5 * g1["w"]):
                continue

            g_ncc, ring_ncc, mae, ring_px = _align_and_verify_ring(gray_f, noise_res, bg_clean_mask, g1, g2, pad=5)
            if g_ncc < 0.93:
                continue

            dev1, dev2 = baseline_dev.get(g1["id"], 0.0), baseline_dev.get(g2["id"], 0.0)
            max_dev = max(dev1, dev2)

            # Halo-free Anti-FP Gate:
            # Case A: Pure-background sensor noise ring correlates strongly (impossible by chance on independent scans!)
            ring_clone = (ring_px >= 24 and ring_ncc >= 0.58 and g_ncc >= 0.94)
            # Case B: Exact pixel identity (mae <= 1.2) + strong baseline jump (>= 3.5 sigma) on non-flat scan
            baseline_clone = (g_ncc >= 0.992 and mae <= 1.2 and max_dev >= 3.5)
            if not (ring_clone or baseline_clone):
                continue

            src_g, dst_g = (g1, g2) if dev2 >= dev1 else (g2, g1)
            matches.append((ring_ncc, g_ncc, mae, max_dev, ring_clone, src_g, dst_g))

    matches.sort(key=lambda m: (m[4], m[0], m[1]), reverse=True)
    kept = []
    used = set()
    for m in matches:
        src_g, dst_g = m[5], m[6]
        if src_g["id"] in used or dst_g["id"] in used:
            continue
        used.add(src_g["id"])
        used.add(dst_g["id"])
        kept.append(m)
        if len(kept) >= 4:
            break

    evidences: List[Dict[str, Any]] = []
    links: List[Dict[str, Any]] = []
    score = 0.0

    for idx, (ring_ncc, g_ncc, mae, max_dev, ring_clone, src_g, dst_g) in enumerate(kept, start=1):
        grp_id = f"DIG-COPY-GRP-{idx}"
        src_key, dst_key = f"{grp_id}-SRC", f"{grp_id}-DST"
        s_box = [int(v * inv_scale) for v in src_g["bbox"]]
        d_box = [int(v * inv_scale) for v in dst_g["bbox"]]
        conf = min(97.0, round((80.0 + ring_ncc * 17.0) if ring_clone else (74.0 + max_dev * 4.0), 1))
        score = max(score, min(93.0, round(76.0 + ring_ncc * 16.0 if ring_clone else 70.0, 2)))

        reason_fa = (
            f"همبستگی شکل رقم ({g_ncc:.3f}) و تکرار غیرطبیعی نویز پس‌زمینه حلقه اطراف رقم ({ring_ncc:.3f})"
            if ring_clone
            else f"تطابق کامل پیکسلی رقم ({g_ncc:.3f}) همراه با انحراف از خط کرسی (Z={max_dev:.1f})"
        )

        evidences.append({
            "temp_key": src_key,
            "rule_code": "DIG-COPY-01",
            "layer_name": "copy_move",
            "severity": "high",
            "confidence": conf,
            "bbox": s_box,
            "linked_group_id": grp_id,
            "role_in_graph": "source_digit",
            "title_fa": f"رقم منبع احتمالی (B#{idx}) — کپی درون‌سندی",
            "description_fa": f"این رقم با رقم مقصد در بخش دیگری از همان سند تطابق غیرعادی دارد: {reason_fa}.",
            "metadata": {"glyph_ncc": round(g_ncc, 4), "ring_noise_ncc": round(ring_ncc, 4), "mae": round(mae, 2)},
        })
        evidences.append({
            "temp_key": dst_key,
            "rule_code": "DIG-COPY-02" if ring_clone else "DIG-COPY-09",
            "layer_name": "combined",
            "severity": "critical" if ring_clone else "high",
            "confidence": conf,
            "bbox": d_box,
            "linked_group_id": grp_id,
            "role_in_graph": "target",
            "title_fa": f"رقم جایگزین‌شده / کپی‌شده (C#{idx})",
            "description_fa": f"احتمال قوی برداشتن رقم از ردیف دیگر همین سند و جایگذاری در این محل: {reason_fa}.",
            "metadata": {"glyph_ncc": round(g_ncc, 4), "ring_noise_ncc": round(ring_ncc, 4), "baseline_dev_z": round(max_dev, 2)},
        })
        links.append({
            "source_key": src_key,
            "target_key": dst_key,
            "relation_label": f"انتقال رقم (B→C #{idx})",
            "confidence": conf,
        })

    return {
        "score": score,
        "confidence": 89.0 if kept else 65.0,
        "evidences": evidences,
        "links": links,
        "meta": {"digits_checked": len(cands), "digit_clones_found": len(kept)},
    }
