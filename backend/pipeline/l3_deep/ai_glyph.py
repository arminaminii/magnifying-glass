"""Layer 3.4 — AI-GLYPH-01: AI-Edited / Upscaled / Inpainted Glyph Distortion Detector.

Directly inspired by real forged pathology/medical documents where AI inpainting or upscaling
melts/warps connected Persian letters and dots (e.g. garbled letterhead glyphs with warped
contours and soft diffusion mid-tone fringes) while leaving other text bands intact.

Execution modes:
1. If ONNX/Triton `ai_glyph_01` model is available -> classifies extracted text-band patches with NN.
2. Always runs lightweight, zero-weight CPU analytical fallback measuring intra-document outliers in:
   - Stroke boundary waviness / contour irregularity (tortuosity = P^2 / (4*pi*A) & convexity defects)
   - Diffusion soft-halo fringe ratio (excess mid-tone transition pixels hugging glyph strokes)
   - High-frequency 2D-FFT spectral energy drop (AI upscaling/inpainting over-smoothing vs real scan)
"""
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np
from pipeline.l2_classical.heatmap_utils import apply_med_roi_exclusion
from .backends import BaseInferenceBackend
from .registry import MODEL_REGISTRY


def _segment_text_bands(gray: np.ndarray, med_roi_masks: List[List[int]], scale: float) -> List[Tuple[int, int, int, int]]:
    h, w = gray.shape[:2]
    adapt = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 14)
    paper_med = float(np.median(gray))
    ink = cv2.bitwise_and(adapt, (gray < max(40.0, paper_med - 25.0)).astype(np.uint8) * 255)
    ink = apply_med_roi_exclusion(ink, med_roi_masks or [], scale=scale)

    row_proj = np.sum(ink > 0, axis=1)
    active = row_proj >= max(8, int(w * 0.015))
    bands: List[Tuple[int, int]] = []
    in_b, start, gap = False, 0, 0
    gap_tol = max(6, int(h * 0.012))
    for y, flg in enumerate(active):
        if flg:
            if not in_b:
                start = y
                in_b = True
            gap = 0
        elif in_b:
            gap += 1
            if gap > gap_tol:
                end = y - gap
                if end - start >= 14:
                    bands.append((start, end))
                in_b = False
    if in_b and (h - start) >= 14:
        bands.append((start, h))

    boxes = []
    for y1, y2 in bands:
        xs = np.where(np.any(ink[y1:y2, :] > 0, axis=0))[0]
        if xs.size < 25:
            continue
        x1, x2 = int(xs[0]), int(xs[-1])
        if (x2 - x1) >= max(60, int(w * 0.12)):
            boxes.append((max(0, x1 - 4), max(0, y1 - 4), min(w, x2 + 4), min(h, y2 + 4)))
    return boxes


def _analyze_band_glyph_distortion(band_gray: np.ndarray) -> Dict[str, float]:
    """Compute AI-distortion cues on a single text band: contour waviness, mid-tone fringe & HF spectrum."""
    h, w = band_gray.shape[:2]
    if h < 12 or w < 40:
        return {"valid": 0.0}

    p5 = float(np.percentile(band_gray, 5))
    p95 = float(np.percentile(band_gray, 95))
    contrast = p95 - p5
    if contrast < 35.0:
        return {"valid": 0.0}

    norm = np.clip((band_gray.astype(np.float32) - p5) / contrast, 0.0, 1.0)
    dark_mask = (norm < 0.35).astype(np.uint8) * 255
    # Mid-tone fringe pixels (0.35..0.78) right around dark strokes — AI diffusion/inpainting creates thick muddy halos
    mid_mask = (norm >= 0.35) & (norm <= 0.78)
    stroke_dil = cv2.dilate(dark_mask, np.ones((7, 7), np.uint8)) > 0
    near_mid = mid_mask & stroke_dil
    dark_px = int(np.sum(dark_mask > 0))
    if dark_px < 40:
        return {"valid": 0.0}

    fringe_ratio = float(np.sum(near_mid)) / float(dark_px + 1e-6)

    # Contour waviness / melted-stroke irregularity:
    # Compare raw contour perimeter against smoothed polygon perimeter (DP epsilon=2.0).
    # Melted/warped AI strokes exhibit irregular wavy bulges & broken micro-fragments.
    contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    irregularities = []
    compactness_vals = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 18.0:
            continue
        perim = cv2.arcLength(cnt, True)
        if perim < 12.0:
            continue
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull) + 1e-6
        solidity = area / hull_area
        # Excess perimeter after gentle Gaussian smoothing indicates melted/wobbly edges
        approx = cv2.approxPolyDP(cnt, 1.8, True)
        approx_p = cv2.arcLength(approx, True) + 1e-6
        waviness = perim / approx_p
        irregularities.append(waviness)
        compactness_vals.append((perim * perim) / (4.0 * np.pi * area + 1e-6) * (1.5 - min(1.0, solidity)))

    if len(irregularities) < 3:
        return {"valid": 0.0}

    # 2D FFT high-frequency ratio on the normalized band
    fft = np.fft.fftshift(np.fft.fft2(norm - float(np.mean(norm))))
    mag = np.abs(fft)
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    rad = np.sqrt(((yy - cy) / max(1.0, h / 2.0)) ** 2 + ((xx - cx) / max(1.0, w / 2.0)) ** 2)
    hf_energy = float(np.mean(mag[rad >= 0.45])) if np.any(rad >= 0.45) else 0.0
    lf_energy = float(np.mean(mag[(rad >= 0.08) & (rad < 0.45)])) + 1e-5
    hf_ratio = hf_energy / lf_energy

    return {
        "valid": 1.0,
        "fringe_ratio": round(fringe_ratio, 4),
        "waviness": round(float(np.percentile(irregularities, 80)), 4),
        "melt_index": round(float(np.percentile(compactness_vals, 80)), 4),
        "hf_ratio": round(hf_ratio, 4),
    }


def run_ai_glyph_detector(
    image_bgr: np.ndarray,
    backend: BaseInferenceBackend,
    med_roi_masks: List[List[int]] = None,
) -> Dict[str, Any]:
    """Run AI-GLYPH-01 (NN via ONNX/Triton if ready + built-in analytical distortion detector)."""
    h, w = image_bgr.shape[:2]
    scale = min(1.0, 1000.0 / max(h, w))
    work = cv2.resize(image_bgr, (max(64, int(w * scale)), max(64, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else image_bgr
    inv_scale = 1.0 / scale
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

    bands = _segment_text_bands(gray, med_roi_masks or [], scale=scale)
    if len(bands) < 3:
        return {"model": "ai_glyph_01", "status": "executed_analytical", "score": 0.0, "confidence": 60.0, "evidences": [], "meta": {"bands": len(bands)}}

    # --- Path 1: NN inference if ai_glyph_01 ONNX/Triton weights are deployed ---
    spec = MODEL_REGISTRY["ai_glyph_01"]
    nn_used = False
    evidences: List[Dict[str, Any]] = []
    score = 0.0

    if backend.is_model_ready(spec.triton_model_name):
        nn_used = True
        ih, iw = spec.input_size
        batch_crops = []
        for (x1, y1, x2, y2) in bands[: spec.max_batch_size]:
            crop = cv2.cvtColor(cv2.resize(work[y1:y2, x1:x2], (iw, ih), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            batch_crops.append((crop.astype(np.float32) / 255.0).transpose(2, 0, 1))
        if batch_crops:
            outs = backend.infer(spec.triton_model_name, {"patches": np.stack(batch_crops, axis=0)})
            if outs:
                probs = np.squeeze(list(outs.values())[0]).flatten()
                for idx, p_val in enumerate(probs.tolist()):
                    if p_val >= 0.65:
                        x1, y1, x2, y2 = bands[idx]
                        score = max(score, round(min(94.0, p_val * 100.0), 2))
                        evidences.append({
                            "rule_code": "AI-GLYPH-01",
                            "layer_name": "edge_sharpness",
                            "severity": "critical" if p_val >= 0.82 else "high",
                            "confidence": round(min(95.0, p_val * 100.0), 1),
                            "bbox": [int(x1 * inv_scale), int(y1 * inv_scale), int(x2 * inv_scale), int(y2 * inv_scale)],
                            "role_in_graph": "target",
                            "title_fa": "اعوجاج حروف ناشی از ویرایش هوش مصنوعی (AI-GLYPH-01 NN)",
                            "description_fa": f"شبکه عصبی تشخیص حروف بازسازی‌شده با AI احتمال اعوجاج {p_val*100:.1f}% را روی این سطر ثبت کرد.",
                            "metadata": {"engine": "nn", "prob": round(p_val, 4)},
                        })

    # --- Path 2: Built-in Zero-Weight Analytical Intra-Document AI-Glyph Melt Detector ---
    stats_list = []
    for box in bands:
        x1, y1, x2, y2 = box
        st = _analyze_band_glyph_distortion(gray[y1:y2, x1:x2])
        if st.get("valid", 0.0) > 0.5:
            stats_list.append((box, st))

    if len(stats_list) >= 3 and not evidences:
        fringes = np.array([s["fringe_ratio"] for _, s in stats_list], dtype=np.float32)
        wavs = np.array([s["waviness"] for _, s in stats_list], dtype=np.float32)
        melts = np.array([s["melt_index"] for _, s in stats_list], dtype=np.float32)
        hfs = np.array([s["hf_ratio"] for _, s in stats_list], dtype=np.float32)

        med_fringe = float(np.median(fringes))
        med_wav = float(np.median(wavs))
        med_melt = float(np.median(melts))
        med_hf = float(np.median(hfs))

        mad_fringe = float(np.median(np.abs(fringes - med_fringe))) + 0.08
        mad_wav = float(np.median(np.abs(wavs - med_wav))) + 0.025
        mad_melt = float(np.median(np.abs(melts - med_melt))) + 0.40

        flagged = []
        for box, st in stats_list:
            z_fringe = (st["fringe_ratio"] - med_fringe) / (1.4826 * mad_fringe)
            z_wav = (st["waviness"] - med_wav) / (1.4826 * mad_wav)
            z_melt = (st["melt_index"] - med_melt) / (1.4826 * mad_melt)
            fringe_ratio = st["fringe_ratio"] / (med_fringe + 1e-4)
            hf_drop = med_hf / (st["hf_ratio"] + 1e-4)

            cues = []
            if fringe_ratio >= 1.75 and z_fringe >= 3.0 and st["fringe_ratio"] >= 0.45:
                cues.append(f"diffusion_fringe={fringe_ratio:.2f}x")
            if z_wav >= 3.2 and st["waviness"] >= med_wav + 0.09:
                cues.append(f"stroke_waviness={st['waviness']:.2f}")
            if z_melt >= 3.5 and st["melt_index"] >= max(3.5, 1.75 * med_melt):
                cues.append(f"glyph_melt={st['melt_index']:.1f}")
            if hf_drop >= 1.45 and st["hf_ratio"] < 0.22:
                cues.append(f"fft_hf_drop={hf_drop:.2f}x")

            # Require >= 2 independent AI-distortion cues on the SAME band (strict anti-FP guardrail!)
            if len(cues) >= 2:
                flagged.append((len(cues), box, st, cues))

        if 1 <= len(flagged) <= max(2, int(0.35 * len(stats_list))):
            flagged.sort(key=lambda t: t[0], reverse=True)
            for cue_cnt, (x1, y1, x2, y2), st, cues in flagged[:3]:
                conf = min(92.0, round(68.0 + cue_cnt * 7.5, 1))
                score = max(score, min(88.0, round(66.0 + cue_cnt * 7.0, 2)))
                evidences.append({
                    "rule_code": "AI-GLYPH-01",
                    "layer_name": "edge_sharpness",
                    "severity": "critical" if cue_cnt >= 3 else "high",
                    "confidence": conf,
                    "bbox": [int(x1 * inv_scale), int(y1 * inv_scale), int(x2 * inv_scale), int(y2 * inv_scale)],
                    "role_in_graph": "target",
                    "title_fa": "اعوجاج و ذوب‌شدگی حروف (احتمال ویرایش/بازسازی با AI)",
                    "description_fa": (
                        f"در این سطر از متن، {cue_cnt} نشانه هم‌زمان از اعوجاج توپولوژی حروف و هاله بازسازی مولد "
                        f"({', '.join(cues)}) نسبت به سایر سطرهای سالم سند مشاهده شد "
                        "(رایج در ابزارهای AI Inpainting / AI Upscale روی حروف متصل فارسی)."
                    ),
                    "metadata": {"engine": "analytical_fft_topology", "cues": cues, **st},
                })

    return {
        "model": "ai_glyph_01",
        "status": "executed_nn" if nn_used else "executed_analytical",
        "score": score,
        "confidence": 85.0 if evidences else 64.0,
        "evidences": evidences,
        "meta": {"bands_analyzed": len(stats_list), "nn_used": nn_used, "flagged_bands": len(evidences)},
    }
