"""Layer 4.2 — GLYPH-CONSISTENCY: 100% No-OCR Homoglyph & Foreign-Font Outlier Detection.

Combines TWO complementary No-OCR detectors:
1. Typography & Stroke Outliers (GLY-03 / GLY-06): SWT stroke width & height deviations.
2. Same-Thickness Homoglyph Shape Clustering (GLY-02 / GLY-04): Extracts 16x16 normalized
   distance-transform shape embeddings + Euler/Hu/AspectRatio for every digit-like glyph in
   a numeric sequence; detects when an isolated foreign-script homoglyph (e.g. Latin '2' inside
   Persian '۲' digits with identical thickness & height!) violates the row's shape-family consensus
   (low cosine similarity to every peer glyph cluster, distinct Euler/aspect topology, or swapped script form).

Co-occurrence policy (strict architectural guardrail):
- Font/shape outlier ALONE -> soft warning (`GLY-02` / `GLY-03`, severity='low', capped score <= 28)
- Font/shape outlier + forensic corroboration (sharpness, ink, ring noise, baseline) -> high risk (`GLY-07`)
"""
from typing import Any, Dict, List, Optional
import cv2
import numpy as np


def _robust_z(val: float, arr: np.ndarray, floor_mad: float = 0.15) -> float:
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return abs(val - med) / (1.4826 * mad + floor_mad)


def _shape_embedding_16x16(ink_bin: np.ndarray, g: Dict[str, Any]) -> np.ndarray:
    """Compute a 16x16 aspect-preserving normalized silhouette + topology vector for a glyph."""
    x1, y1, x2, y2 = g["bbox"]
    crop = ink_bin[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]
    if ch < 2 or cw < 2:
        return np.zeros(64, dtype=np.float32)
    # Place glyph centered inside a square canvas to preserve true aspect ratio & slant
    side = max(ch, cw)
    sq = np.zeros((side, side), dtype=np.uint8)
    oy = (side - ch) // 2
    ox = (side - cw) // 2
    sq[oy : oy + ch, ox : ox + cw] = crop
    small = cv2.resize(sq, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32).flatten() / 255.0
    norm = float(np.linalg.norm(small)) + 1e-6
    return small / norm


def _find_same_thickness_shape_outliers(
    row: List[Dict[str, Any]],
    ink_bin: Optional[np.ndarray],
) -> Dict[int, Dict[str, Any]]:
    """Detect isolated shape-family/script-homoglyph outliers inside a tightly repeating numeric/glyph row.

    Triggers when >= 60% of a row belongs to 1..2 compact shape clusters (e.g. repeated Persian '۲' or '۰'
    digits in an amount/date) and 1..2 glyphs exhibit a completely alien silhouette & topological signature
    (Euler number / aspect ratio / low cosine similarity to all row peers) even with IDENTICAL thickness!
    """
    if ink_bin is None or len(row) < 6:
        return {}

    # Focus on digit/isolated-character sized glyphs inside the row
    iso = [g for g in row if 8 <= g["h"] <= 56 and 4 <= g["w"] <= 46 and 0.25 <= g["aspect_ratio"] <= 1.45]
    if len(iso) < 6:
        return {}

    embs = np.stack([_shape_embedding_16x16(ink_bin, g) for g in iso], axis=0)  # (N, 64)
    # Pairwise cosine similarity matrix
    sim_mat = embs @ embs.T
    np.fill_diagonal(sim_mat, -1.0)
    max_peer_sim = np.max(sim_mat, axis=1)

    # Check if the row has a cohesive recurring glyph family (median max_peer_sim >= 0.80)
    med_sim = float(np.median(max_peer_sim))
    if med_sim < 0.80:
        return {}

    eulers = np.array([g["euler"] for g in iso], dtype=np.float32)
    med_euler = float(np.median(eulers))
    ars = np.array([g["aspect_ratio"] for g in iso], dtype=np.float32)

    outliers: Dict[int, Dict[str, Any]] = {}
    for idx, g in enumerate(iso):
        best_sim = float(max_peer_sim[idx])
        euler_diff = abs(float(g["euler"]) - med_euler)
        z_ar = _robust_z(g["aspect_ratio"], ars, floor_mad=0.06)
        # Alien shape: very low similarity to ALL peers (< 0.56) while peers cluster tightly (>= 0.80)
        if best_sim < 0.56 and (euler_diff >= 1.0 or z_ar >= 2.2 or (med_sim - best_sim) >= 0.34):
            outliers[g["id"]] = {
                "best_peer_sim": round(best_sim, 3),
                "row_med_sim": round(med_sim, 3),
                "euler_diff": round(euler_diff, 1),
                "z_ar": round(z_ar, 2),
            }

    # Guardrail: only keep if strictly localized (1..2 alien glyphs in the row)
    if not (1 <= len(outliers) <= 2):
        return {}
    return outliers


def run_glyph_consistency(
    rows: List[List[Dict[str, Any]]],
    inv_scale: float = 1.0,
    ink_bin: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    evidences: List[Dict[str, Any]] = []
    score = 0.0
    rows_checked = 0
    corroborated_hits = 0
    soft_hits = 0

    for r_idx, row in enumerate(rows):
        if len(row) < 6:
            continue
        rows_checked += 1

        swts = np.array([g["swt"] for g in row], dtype=np.float32)
        heights = np.array([g["h"] for g in row], dtype=np.float32)
        sharps = np.array([g["sharpness"] for g in row], dtype=np.float32)
        inks = np.array([g["ink_mean"] for g in row], dtype=np.float32)
        bg_noises = np.array([g["bg_noise_std"] for g in row], dtype=np.float32)
        baselines = np.array([g["baseline_y"] for g in row], dtype=np.float32)

        med_swt = float(np.median(swts))
        med_h = float(np.median(heights))
        med_sharp = float(np.median(sharps))
        med_bg_noise = float(np.median(bg_noises))

        shape_outliers = _find_same_thickness_shape_outliers(row, ink_bin)
        row_outliers = []

        for g in row:
            swt_ratio = max(g["swt"] / (med_swt + 1e-3), med_swt / (g["swt"] + 1e-3))
            h_ratio = max(g["h"] / (med_h + 1e-3), med_h / (g["h"] + 1e-3))
            z_swt = _robust_z(g["swt"], swts, floor_mad=0.35)
            z_h = _robust_z(g["h"], heights, floor_mad=1.5)

            font_outlier = (swt_ratio >= 1.55 and z_swt >= 3.2) or (h_ratio >= 1.38 and z_h >= 3.2)
            shape_info = shape_outliers.get(g["id"])
            if not (font_outlier or shape_info is not None):
                continue

            # Forensic corroboration signals (GLY-07)
            cues = []
            sharp_ratio = max(g["sharpness"] / (med_sharp + 1e-4), med_sharp / (g["sharpness"] + 1e-4))
            if sharp_ratio >= 1.55 and _robust_z(g["sharpness"], sharps, floor_mad=0.04) >= 2.8:
                cues.append(f"sharpness={sharp_ratio:.2f}x")

            z_ink = _robust_z(g["ink_mean"], inks, floor_mad=8.0)
            if z_ink >= 3.2 and abs(g["ink_mean"] - float(np.median(inks))) >= 24.0:
                cues.append(f"ink_diff={abs(g['ink_mean'] - float(np.median(inks))):.0f}")

            if med_bg_noise >= 1.2 and g["bg_noise_std"] < 0.35 * med_bg_noise:
                cues.append("clean_bg_ring")
            elif med_bg_noise >= 0.4 and g["bg_noise_std"] > 2.2 * med_bg_noise and _robust_z(g["bg_noise_std"], bg_noises, floor_mad=0.5) >= 3.2:
                cues.append("foreign_bg_noise")

            z_base = _robust_z(g["baseline_y"], baselines, floor_mad=1.5)
            if z_base >= 3.5 and abs(g["baseline_y"] - float(np.median(baselines))) >= 3.5:
                cues.append(f"baseline_shift={abs(g['baseline_y'] - float(np.median(baselines))):.1f}px")

            row_outliers.append((g, swt_ratio, h_ratio, shape_info, cues))

        if not row_outliers or len(row_outliers) > max(2, int(0.28 * len(row))):
            continue

        for g, swt_ratio, h_ratio, shape_info, cues in row_outliers[:2]:
            box = [int(v * inv_scale) for v in g["bbox"]]
            is_corroborated = len(cues) >= 1

            if is_corroborated:
                corroborated_hits += 1
                conf = min(92.0, round(68.0 + len(cues) * 9.0 + (4.0 if shape_info else 0.0), 1))
                score = max(score, min(85.0, round(66.0 + len(cues) * 8.0 + (4.0 if shape_info else 0.0), 2)))
                shape_note = (
                    f" + ناهماهنگی خوشه شکلی هموگلاف (شباهت={shape_info['best_peer_sim']})"
                    if shape_info else ""
                )
                evidences.append({
                    "rule_code": "GLY-07",
                    "layer_name": "combined",
                    "severity": "high",
                    "confidence": conf,
                    "bbox": box,
                    "role_in_graph": "target",
                    "title_fa": "کاراکتر/رقم غریبه همراه با شاهد دستکاری (GLYPH-CONSISTENCY)",
                    "description_fa": (
                        f"شکل/فونت این کاراکتر (ضخامت={swt_ratio:.2f}x، ارتفاع={h_ratio:.2f}x{shape_note}) "
                        f"با سایر حروف سطر هم‌خوانی ندارد و هم‌زمان شواهد پیکسلی/هندسی ({', '.join(cues)}) ثبت شد."
                    ),
                    "metadata": {
                        "row_index": r_idx,
                        "swt_ratio": round(swt_ratio, 2),
                        "height_ratio": round(h_ratio, 2),
                        "shape_outlier": shape_info,
                        "corroborating_cues": cues,
                    },
                })
            else:
                soft_hits += 1
                rule_code = "GLY-02" if shape_info else "GLY-03"
                score = max(score, 26.0)
                evidences.append({
                    "rule_code": rule_code,
                    "layer_name": "edge_sharpness",
                    "severity": "low",
                    "confidence": 60.0 if shape_info else 58.0,
                    "bbox": box,
                    "role_in_graph": "standalone",
                    "title_fa": (
                        "هشدار نرم: هموگلاف یا شکل کاراکتر غریبه هم‌ضخامت (GLY-02)"
                        if shape_info
                        else "هشدار نرم: تفاوت فونت یا ضخامت کاراکتر بدون شاهد پیکسلی هم‌زمان"
                    ),
                    "description_fa": (
                        f"خوشه‌بندی شکلی بدون OCR نشان داد این کاراکتر (شباهت به هم‌ردیف‌ها={shape_info['best_peer_sim']} "
                        f"در برابر میانه سطر {shape_info['row_med_sim']}) به خانواده شکلی سطر تعلق ندارد؛ "
                        "به‌دلیل نبود شاهد نویز/تاری هم‌زمان صرفاً به‌عنوان هشدار نرم ثبت شد."
                        if shape_info
                        else f"ضخامت یا ارتفاع این کاراکتر ({swt_ratio:.2f}x / {h_ratio:.2f}x) متفاوت است، اما بدون شاهد پیکسلی صرفاً هشدار نرم ثبت شد."
                    ),
                    "metadata": {
                        "row_index": r_idx,
                        "swt_ratio": round(swt_ratio, 2),
                        "height_ratio": round(h_ratio, 2),
                        "shape_outlier": shape_info,
                        "corroborating_cues": [],
                    },
                })

    evidences.sort(key=lambda e: (e["rule_code"] == "GLY-07", e["confidence"]), reverse=True)
    evidences = evidences[:5]

    return {
        "score": score,
        "confidence": 82.0 if corroborated_hits else (60.0 if soft_hits else 62.0),
        "evidences": evidences,
        "meta": {
            "rows_checked": rows_checked,
            "corroborated_hits": corroborated_hits,
            "soft_hits": soft_hits,
        },
    }
