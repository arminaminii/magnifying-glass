"""Layer 4.3 — ROW-PAIR-01: Label-vs-Value Consistency on the Same Horizontal Row (100% No-OCR).

Directly inspired by pharmacy/clinic receipts where the printed field label on the right
(e.g. 'نام کامل بیمار:') retains original font/stroke/sharpness/noise, while the replaced value
on the left ('فریده شیری') has a different font thickness, height, sharpness, or cleaner background.

Uses intra-document consensus across all paired rows so that forms where *every* row naturally
uses bold labels and regular values do NOT trigger false positives.
"""
from typing import Any, Dict, List, Tuple
import numpy as np


def _split_row_into_label_and_value(row: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split a sorted horizontal row at its largest inter-glyph horizontal gap (Label vs Value)."""
    if len(row) < 6:
        return [], []
    gaps = []
    for i in range(len(row) - 1):
        g = row[i + 1]["x"] - (row[i]["x"] + row[i]["w"])
        gaps.append((g, i + 1))

    med_w = float(np.median([x["w"] for x in row]))
    # Search for a clear column/field gap in the middle 20%..80% of the row's glyph count
    lo = max(2, int(len(row) * 0.22))
    hi = min(len(row) - 2, int(len(row) * 0.78))
    mid_gaps = [(g, idx) for g, idx in gaps if lo <= idx <= hi]
    if not mid_gaps:
        return [], []

    best_gap, split_idx = max(mid_gaps, key=lambda t: t[0])
    if best_gap < max(14.0, 1.35 * med_w):
        # Fallback: split at spatial midpoint if row spans a wide width
        span = (row[-1]["x"] + row[-1]["w"]) - row[0]["x"]
        if span < 180:
            return [], []
        mid_x = row[0]["x"] + span * 0.5
        left = [g for g in row if g["cx"] < mid_x]
        right = [g for g in row if g["cx"] >= mid_x]
        if len(left) >= 3 and len(right) >= 3:
            return left, right
        return [], []

    left = row[:split_idx]
    right = row[split_idx:]
    if len(left) < 3 or len(right) < 3:
        return [], []
    return left, right


def _segment_stats(seg: List[Dict[str, Any]]) -> Dict[str, float]:
    return {
        "swt": float(np.median([g["swt"] for g in seg])),
        "h": float(np.median([g["h"] for g in seg])),
        "sharp": float(np.median([g["sharpness"] for g in seg])),
        "ink": float(np.median([g["ink_mean"] for g in seg])),
        "bg_noise": float(np.median([g["bg_noise_std"] for g in seg])),
        "bbox": [
            min(g["bbox"][0] for g in seg),
            min(g["bbox"][1] for g in seg),
            max(g["bbox"][2] for g in seg),
            max(g["bbox"][3] for g in seg),
        ],
    }


def run_row_pair_analysis(
    rows: List[List[Dict[str, Any]]],
    inv_scale: float = 1.0,
) -> Dict[str, Any]:
    paired = []
    for r_idx, row in enumerate(rows):
        left, right = _split_row_into_label_and_value(row)
        if not left or not right:
            continue
        ls = _segment_stats(left)
        rs = _segment_stats(right)

        swt_log_ratio = abs(np.log((ls["swt"] + 0.2) / (rs["swt"] + 0.2)))
        h_log_ratio = abs(np.log((ls["h"] + 1.0) / (rs["h"] + 1.0)))
        sharp_log_ratio = abs(np.log((ls["sharp"] + 0.02) / (rs["sharp"] + 0.02)))
        ink_diff = abs(ls["ink"] - rs["ink"])
        bg_noise_ratio = max((ls["bg_noise"] + 0.2) / (rs["bg_noise"] + 0.2), (rs["bg_noise"] + 0.2) / (ls["bg_noise"] + 0.2))

        paired.append({
            "row_index": r_idx,
            "left": ls,
            "right": rs,
            "swt_lr": float(swt_log_ratio),
            "h_lr": float(h_log_ratio),
            "sharp_lr": float(sharp_log_ratio),
            "ink_diff": float(ink_diff),
            "bg_nr": float(bg_noise_ratio),
        })

    if len(paired) < 3:
        return {"score": 0.0, "confidence": 58.0, "evidences": [], "meta": {"paired_rows": len(paired)}}

    # Document-level consensus of how much Label and Value normally differ
    med_swt_lr = float(np.median([p["swt_lr"] for p in paired]))
    med_h_lr = float(np.median([p["h_lr"] for p in paired]))
    med_sharp_lr = float(np.median([p["sharp_lr"] for p in paired]))
    med_ink = float(np.median([p["ink_diff"] for p in paired]))
    med_bg_nr = float(np.median([p["bg_nr"] for p in paired]))

    evidences: List[Dict[str, Any]] = []
    score = 0.0
    flagged_rows = []

    for p in paired:
        divergent_cues = []
        if p["swt_lr"] - med_swt_lr >= 0.30 and p["swt_lr"] >= 0.35:
            divergent_cues.append(f"stroke_ratio={np.exp(p['swt_lr']):.2f}x")
        if p["h_lr"] - med_h_lr >= 0.24 and p["h_lr"] >= 0.28:
            divergent_cues.append(f"height_ratio={np.exp(p['h_lr']):.2f}x")
        if p["sharp_lr"] - med_sharp_lr >= 0.35 and p["sharp_lr"] >= 0.42:
            divergent_cues.append(f"sharpness_ratio={np.exp(p['sharp_lr']):.2f}x")
        if p["ink_diff"] - med_ink >= 22.0 and p["ink_diff"] >= 26.0:
            divergent_cues.append(f"ink_diff={p['ink_diff']:.0f}")
        if p["bg_nr"] - med_bg_nr >= 0.90 and p["bg_nr"] >= 1.90:
            divergent_cues.append(f"bg_noise_ratio={p['bg_nr']:.2f}x")

        # Require >= 2 independent visual discrepancies on the SAME row
        if len(divergent_cues) >= 2:
            flagged_rows.append((len(divergent_cues), p, divergent_cues))

    # Must be a localized anomaly (not > 40% of all rows)
    if 1 <= len(flagged_rows) <= max(2, int(0.40 * len(paired))):
        flagged_rows.sort(key=lambda t: t[0], reverse=True)
        for cue_count, p, cues in flagged_rows[:3]:
            # Highlight the left segment (in RTL Persian forms, Value is typically on the left)
            # or union of both segments if unsure — here we box the Value side (left) cleanly
            vbox = [int(v * inv_scale) for v in p["left"]["bbox"]]
            conf = min(92.0, round(66.0 + cue_count * 8.0, 1))
            score = max(score, min(86.0, round(62.0 + cue_count * 8.0, 2)))
            evidences.append({
                "rule_code": "ROW-PAIR-01",
                "layer_name": "edge_sharpness",
                "severity": "high" if cue_count >= 3 else "medium",
                "confidence": conf,
                "bbox": vbox,
                "role_in_graph": "target",
                "title_fa": "ناهماهنگی فونت/وضوح مقدار با برچسب همان سطر (ROW-PAIR-01)",
                "description_fa": (
                    f"در این سطر، بخش مقدار با برچسب کنار دستش در {cue_count} ویژگی بصری "
                    f"({', '.join(cues)}) تفاوت غیرعادی نسبت به سایر سطرهای سند دارد "
                    "(نشانه جایگزینی نام، کد ملی یا مبلغ کنار برچسب چاپی)."
                ),
                "metadata": {"row_index": p["row_index"], "cues": cues},
            })

    return {
        "score": score,
        "confidence": 84.0 if evidences else 62.0,
        "evidences": evidences,
        "meta": {"paired_rows": len(paired), "flagged_rows": len(evidences)},
    }
