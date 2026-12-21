"""Layer 2.7 — Classical Forensics Supplement: Popescu-Farid Resampling, CFA/Demosaicing & Benford DCT.

Completes all classical algorithms from the Phase 2 blueprint:
- RESAMP-01: Popescu-Farid style 2D-FFT periodic peak detection on second-derivative residual
  to detect resized/rotated patches (e.g. scaled signatures/numbers) against natural document background.
- CFA-INCONSIST-01: 2x2 Bayer demosaicing residual variance inconsistency across color channels
  (activated only on genuine RGB camera photos with strong global CFA periodicity to keep 0% FPR on scans).
- BENFORD-DCT-01: First-digit Benford's Law divergence on 8x8 DCT AC coefficients for double-JPEG forensics.
"""
from typing import Any, Dict, List
import cv2
import numpy as np
from .heatmap_utils import apply_med_roi_exclusion, extract_hotspot_boxes, normalize_map

# Standard Benford's Law first-digit probabilities for digits 1..9
BENFORD_EXPECTED = np.array([np.log10(1.0 + 1.0 / d) for d in range(1, 10)], dtype=np.float32)


def _compute_benford_dct_divergence(gray_u8: np.ndarray) -> Dict[str, float]:
    """Compute first-digit Benford divergence (JS-divergence & L1 error) on 8x8 DCT AC coefficients."""
    h, w = gray_u8.shape[:2]
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    if h8 < 64 or w8 < 64:
        return {"valid": 0.0, "l1_div": 0.0, "js_div": 0.0, "ac_count": 0}

    # Crop center up to 512x512 aligned to 8x8 grid for fast DCT
    max_b = 64  # 64*8 = 512px
    bh = min(h8 // 8, max_b)
    bw = min(w8 // 8, max_b)
    sub = gray_u8[: bh * 8, : bw * 8].astype(np.float32) - 128.0

    # Vectorized 8x8 block DCT via cv2.dct over sampled blocks (stride 2 if large)
    step = 2 if (bh * bw > 1600) else 1
    ac_vals = []
    for by in range(0, bh, step):
        for bx in range(0, bw, step):
            blk = sub[by * 8 : (by + 1) * 8, bx * 8 : (bx + 1) * 8]
            dct_b = cv2.dct(blk)
            # Low/mid frequency AC coefficients (indices 1..15 in raster order)
            flat = np.abs(dct_b.flatten()[1:16])
            nonzero = flat[flat >= 1.5]
            if nonzero.size:
                ac_vals.append(nonzero)

    if not ac_vals:
        return {"valid": 0.0, "l1_div": 0.0, "js_div": 0.0, "ac_count": 0}

    all_ac = np.concatenate(ac_vals)
    if all_ac.size < 400:
        return {"valid": 0.0, "l1_div": 0.0, "js_div": 0.0, "ac_count": int(all_ac.size)}

    # Leading decimal digit in 1..9: floor(x / 10^floor(log10(x)))
    exps = np.floor(np.log10(all_ac + 1e-9))
    first_digits = np.floor(all_ac / (10.0 ** exps)).astype(np.int32)
    valid_d = first_digits[(first_digits >= 1) & (first_digits <= 9)]
    if valid_d.size < 300:
        return {"valid": 0.0, "l1_div": 0.0, "js_div": 0.0, "ac_count": int(valid_d.size)}

    counts = np.bincount(valid_d, minlength=10)[1:10].astype(np.float32)
    probs = counts / (float(np.sum(counts)) + 1e-6)

    l1_div = float(np.sum(np.abs(probs - BENFORD_EXPECTED)))
    m = 0.5 * (probs + BENFORD_EXPECTED)
    kl_p = float(np.sum(np.where(probs > 1e-7, probs * np.log((probs + 1e-9) / (m + 1e-9)), 0.0)))
    kl_q = float(np.sum(BENFORD_EXPECTED * np.log(BENFORD_EXPECTED / (m + 1e-9))))
    js_div = 0.5 * (kl_p + kl_q)

    return {
        "valid": 1.0,
        "l1_div": round(l1_div, 4),
        "js_div": round(js_div, 5),
        "ac_count": int(valid_d.size),
    }


def _patch_resampling_peak_score(patch_gray: np.ndarray) -> float:
    """Popescu-Farid inspired 2D-FFT periodic peak ratio on second-derivative residual."""
    h, w = patch_gray.shape[:2]
    if h < 48 or w < 48:
        return 0.0
    f = patch_gray.astype(np.float32)
    if float(np.std(f)) < 6.0:
        return 0.0

    # Laplacian / 2nd-derivative linear prediction residual (exposes bilinear/bicubic resampling periodicity)
    lap = cv2.Laplacian(f, cv2.CV_32F, ksize=3)
    # Apply Hann window to eliminate border FFT cross-artifacts
    wy = np.hanning(h).astype(np.float32)
    wx = np.hanning(w).astype(np.float32)
    win = np.outer(wy, wx)
    res_w = (lap - float(np.mean(lap))) * win

    # Probability-like magnitude spectrum (gamma-compressed)
    spec = np.abs(np.fft.fftshift(np.fft.fft2(res_w)))
    spec_log = np.log1p(spec)

    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    rad = np.sqrt(((yy - cy) / max(1.0, h / 2.0)) ** 2 + ((xx - cx) / max(1.0, w / 2.0)) ** 2)

    # Exclude DC center (rad < 0.14) AND pure horizontal/vertical axes (which carry printed text/line harmonics!)
    ax_mask = (np.abs(yy - cy) <= 3) | (np.abs(xx - cx) <= 3)
    annulus = (rad >= 0.16) & (rad <= 0.88) & (~ax_mask)
    vals = spec_log[annulus]
    if vals.size < 100:
        return 0.0

    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) + 0.05
    z_vals = (vals - med) / (1.4826 * mad)
    # Sharp isolated periodic spectral spikes have very high max-to-98th ratio
    peak_z = float(np.max(z_vals))
    p99 = float(np.percentile(z_vals, 99.0))
    return round(max(0.0, peak_z - 0.5 * p99), 3)


def _compute_cfa_block_map(image_bgr: np.ndarray, block: int = 32) -> Dict[str, Any]:
    """Estimate 2x2 Bayer CFA demosaicing consistency across RGB patches (green-channel bilinear residual)."""
    h, w = image_bgr.shape[:2]
    if h < 128 or w < 128 or image_bgr.ndim != 3:
        return {"valid": False, "peak_z": 0.0, "map": np.zeros((max(1, h // block), max(1, w // block)), np.float32)}

    # Check if image actually has real color variation (skip grayscale/B&W scans)
    b, g, r = cv2.split(image_bgr.astype(np.float32))
    chroma_std = float(np.std(r - g) + np.std(b - g))
    if chroma_std < 8.0:
        return {"valid": False, "peak_z": 0.0, "map": np.zeros((h // block, w // block), np.float32)}

    # Bilinear interpolation error on Green channel: compares even-parity (quincunx) vs odd-parity pixels
    k_cross = np.array([[0, 0.25, 0], [0.25, -1.0, 0.25], [0, 0.25, 0]], dtype=np.float32)
    err = np.abs(cv2.filter2D(g, cv2.CV_32F, k_cross))

    gh, gw = h // block, w // block
    cfa_score = np.zeros((gh, gw), dtype=np.float32)
    for by in range(gh):
        for bx in range(gw):
            patch = err[by * block : (by + 1) * block, bx * block : (bx + 1) * block]
            # Quincunx checkerboard masks
            e0 = patch[0::2, 0::2]
            e1 = patch[1::2, 1::2]
            o0 = patch[0::2, 1::2]
            o1 = patch[1::2, 0::2]
            var_even = float(np.var(np.concatenate([e0.ravel(), e1.ravel()])))
            var_odd = float(np.var(np.concatenate([o0.ravel(), o1.ravel()])))
            # Ratio near 1.0 = no Bayer pattern (pasted/resized); strong asymmetry = camera CFA
            cfa_score[by, bx] = abs(np.log((var_even + 0.5) / (var_odd + 0.5)))

    global_cfa = float(np.median(cfa_score))
    # Only flag CFA inconsistency if the host photo genuinely carries a camera Bayer fingerprint
    if global_cfa < 0.22:
        return {"valid": False, "global_cfa": round(global_cfa, 4), "peak_z": 0.0, "map": np.zeros_like(cfa_score)}

    mad = float(np.median(np.abs(cfa_score - global_cfa))) + 0.03
    # Regions where CFA drops sharply below global camera CFA
    drop_z = np.clip((global_cfa - cfa_score) / (1.4826 * mad), 0.0, 12.0)
    return {
        "valid": True,
        "global_cfa": round(global_cfa, 4),
        "peak_z": round(float(np.percentile(drop_z, 99.0)), 2),
        "map": drop_z,
    }


def run_cfa_resampling_benford(
    image_bgr: np.ndarray,
    is_jpeg: bool = True,
    med_roi_masks: List[List[int]] = None,
) -> Dict[str, Any]:
    """Run Popescu-Farid Resampling, CFA/Demosaicing consistency, and Benford DCT checks."""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Benford's Law on 8x8 DCT AC coefficients (JPEG forensics)
    benford = _compute_benford_dct_divergence(gray) if is_jpeg else {"valid": 0.0, "l1_div": 0.0, "js_div": 0.0, "ac_count": 0}

    # 2. Localized Popescu-Farid Resampling Grid (96x96 tiles, stride 48)
    scale = min(1.0, 900.0 / max(h, w))
    work_g = cv2.resize(gray, (max(96, int(w * scale)), max(96, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    wh, ww = work_g.shape[:2]
    inv_scale = 1.0 / scale

    tile, step = 96, 48
    resamp_map = np.zeros((wh, ww), dtype=np.float32)
    tile_scores: List[tuple] = []
    for y in range(0, wh - tile + 1, step):
        for x in range(0, ww - tile + 1, step):
            sc = _patch_resampling_peak_score(work_g[y : y + tile, x : x + tile])
            if sc > 0.0:
                tile_scores.append((x, y, sc))
                resamp_map[y : y + tile, x : x + tile] = np.maximum(resamp_map[y : y + tile, x : x + tile], sc)

    resamp_map = apply_med_roi_exclusion(resamp_map, med_roi_masks or [], scale=scale)

    evidences: List[Dict[str, Any]] = []
    score = 0.0
    peak_resamp_z = 0.0

    if len(tile_scores) >= 6:
        arr = np.array([t[2] for t in tile_scores], dtype=np.float32)
        med_r = float(np.median(arr))
        mad_r = float(np.median(np.abs(arr - med_r))) + 0.35
        z_map = np.clip((resamp_map - med_r) / (1.4826 * mad_r), 0.0, 15.0)
        peak_resamp_z = float(np.max(z_map))
        max_raw_sc = float(np.max(arr))

        # Require BOTH strong intra-document outlier (Z >= 6.5) AND strong absolute spectral spike (>= 7.5)
        if peak_resamp_z >= 6.5 and max_raw_sc >= 7.5:
            norm_z = normalize_map(z_map, low_pct=50.0, high_pct=99.8)
            boxes = extract_hotspot_boxes(norm_z, threshold=0.78, min_area_ratio=0.004, max_area_ratio=0.35, max_boxes=2, scale_to_raw=inv_scale)
            if boxes:
                score = max(score, min(82.0, round(54.0 + min(26.0, (peak_resamp_z - 5.5) * 4.5), 2)))
                for box, _ in boxes:
                    evidences.append({
                        "rule_code": "RESAMP-01",
                        "layer_name": "edge_sharpness",
                        "severity": "high" if peak_resamp_z >= 8.0 else "medium",
                        "confidence": min(88.0, round(64.0 + min(22.0, (peak_resamp_z - 5.5) * 4.0), 1)),
                        "bbox": box,
                        "role_in_graph": "target",
                        "title_fa": "آثار بازنمونه‌گیری / تغییر اندازه یا چرخش دیجیتال (RESAMP-01)",
                        "description_fa": (
                            f"در طیف 2D-FFT مشتق دوم این ناحیه قله‌های تناوبی بازنمونه‌گیری (Popescu-Farid) "
                            f"با امتیاز Z={peak_resamp_z:.1f} مشاهده شد؛ نشانه Resize یا Rotate شدن قطعه الحاقی."
                        ),
                        "metadata": {"peak_resamp_z": round(peak_resamp_z, 2), "max_spectral_peak": round(max_raw_sc, 2)},
                    })

    # 3. CFA / Demosaicing inconsistency (only on genuine camera RGB photos)
    cfa = _compute_cfa_block_map(image_bgr, block=32)
    if cfa.get("valid") and cfa.get("peak_z", 0.0) >= 5.2:
        cfa_full = cv2.resize(cfa["map"], (ww, wh), interpolation=cv2.INTER_LINEAR)
        cfa_full = apply_med_roi_exclusion(cfa_full, med_roi_masks or [], scale=scale)
        cfa_norm = normalize_map(cfa_full, low_pct=40.0, high_pct=99.5)
        cfa_boxes = extract_hotspot_boxes(cfa_norm, threshold=0.78, min_area_ratio=0.004, max_area_ratio=0.35, max_boxes=2, scale_to_raw=inv_scale)
        if cfa_boxes:
            score = max(score, 70.0)
            for box, _ in cfa_boxes:
                evidences.append({
                    "rule_code": "CFA-INCONSIST-01",
                    "layer_name": "noise_variance",
                    "severity": "medium",
                    "confidence": 76.0,
                    "bbox": box,
                    "role_in_graph": "target",
                    "title_fa": "شکستگی الگوی درون‌یابی رنگ سنسور دوربین (CFA/Demosaicing)",
                    "description_fa": (
                        f"الگوی Bayer/CFA دوربین در این بخش نسبت به کل عکس افت شدید دارد (Z={cfa['peak_z']:.1f})؛ "
                        "نشانه ویرایش پیکسلی یا درج ناحیه خارجی."
                    ),
                    "metadata": {"global_cfa": cfa.get("global_cfa"), "peak_z": cfa.get("peak_z")},
                })

    # 4. Benford's Law soft/medium alert on severe double-JPEG DCT divergence
    if is_jpeg and benford.get("valid", 0.0) > 0.5 and benford["js_div"] >= 0.045 and benford["l1_div"] >= 0.36:
        score = max(score, 32.0)  # Soft corroborating signal (never high_risk alone)
        evidences.append({
            "rule_code": "BENFORD-DCT-01",
            "layer_name": "jpeg_grid",
            "severity": "low",
            "confidence": 64.0,
            "bbox": [],
            "role_in_graph": "standalone",
            "title_fa": "انحراف توزیع ضرایب DCT از قانون بنفورد (احتمال فشرده‌سازی مضاعف JPEG)",
            "description_fa": (
                f"توزیع رقم اول ضرایب AC در بلوک‌های ۸×۸ JPEG انحراف معناداری از قانون بنفورد دارد "
                f"(JS={benford['js_div']:.4f}، L1={benford['l1_div']:.3f})."
            ),
            "metadata": benford,
        })

    return {
        "score": score,
        "confidence": 76.0 if evidences else 60.0,
        "evidences": evidences,
        "heatmap_norm": normalize_map(resamp_map, low_pct=50.0, high_pct=99.5),
        "meta": {
            "peak_resamp_z": round(peak_resamp_z, 2),
            "cfa_valid": bool(cfa.get("valid")),
            "cfa_peak_z": cfa.get("peak_z", 0.0),
            "benford_dct": benford,
        },
    }
