"""Layer 5.2a — Standardized 24-Feature Vector Extraction for Calibrated Tabular Fusion & HITL."""
from typing import Any, Dict, List, Tuple

FEATURE_NAMES: Tuple[str, ...] = (
    "l0_alert_score",
    "l2_score",
    "l3_score",
    "l4_score",
    "l45_score",
    "max_layer_score",
    "second_layer_score",
    "firing_layers_count",
    "cmfd_max_conf",
    "void_bg_max_conf",
    "skew_blur_max_conf",
    "prn_defect_max_conf",
    "noise_max_conf",
    "ela_jpeg_max_conf",
    "dig_copy_max_conf",
    "glyph_corrob_max_conf",
    "glyph_soft_only",
    "row_pair_max_conf",
    "dotline_max_conf",
    "hand_ink_max_conf",
    "sign_stamp_max_conf",
    "ai_glyph_or_dl_max_conf",
    "crossdoc_max_conf",
    "graph_corroboration_score",
)


def _max_conf_matching(evidences: List[Dict[str, Any]], prefixes: Tuple[str, ...]) -> float:
    best = 0.0
    for ev in evidences or []:
        code = str(ev.get("rule_code", "")).upper()
        if any(code.startswith(p) for p in prefixes):
            best = max(best, float(ev.get("confidence", 0.0)))
    return round(best, 2)


def extract_fusion_features(
    l0_alert_score: float,
    l2_score: float,
    l3_score: float,
    l4_score: float,
    l45_score: float,
    all_evidences: List[Dict[str, Any]],
    graph_metrics: Dict[str, Any],
) -> Dict[str, float]:
    layer_scores = [float(l0_alert_score), float(l2_score), float(l3_score), float(l4_score), float(l45_score)]
    sorted_ls = sorted(layer_scores, reverse=True)
    max_ls = sorted_ls[0]
    second_ls = sorted_ls[1] if len(sorted_ls) > 1 else 0.0
    firing_layers = sum(1 for s in layer_scores if s >= 30.0)

    cmfd_conf = _max_conf_matching(all_evidences, ("CMFD-", "BG-COPY"))
    void_conf = _max_conf_matching(all_evidences, ("VOID-BG",))
    skew_conf = _max_conf_matching(all_evidences, ("SKEW-BLUR", "RESAMP-"))
    prn_conf = _max_conf_matching(all_evidences, ("PRN-DEFECT",))
    noise_conf = _max_conf_matching(all_evidences, ("NOISE-", "CFA-"))
    ela_jpeg_conf = _max_conf_matching(all_evidences, ("ELA-", "JPEG-GRID", "BENFORD-"))
    dig_conf = _max_conf_matching(all_evidences, ("DIG-COPY",))
    gly_corrob_conf = _max_conf_matching(all_evidences, ("GLY-07",))
    gly_soft_conf = _max_conf_matching(all_evidences, ("GLY-02", "GLY-03"))
    row_pair_conf = _max_conf_matching(all_evidences, ("ROW-PAIR",))
    dotline_conf = _max_conf_matching(all_evidences, ("DOTLINE-",))
    hand_ink_conf = _max_conf_matching(all_evidences, ("HAND-INK",))
    sign_conf = _max_conf_matching(all_evidences, ("SIGN-",))
    dl_conf = _max_conf_matching(all_evidences, ("AI-GLYPH", "TRUFOR-", "CATNET-", "SAFIRE-", "DOCTAMPER-", "AIGC-"))
    cross_conf = _max_conf_matching(all_evidences, ("CROSS-",))

    other_strong = max(
        l0_alert_score, cmfd_conf, void_conf, skew_conf, prn_conf, noise_conf,
        ela_jpeg_conf, dig_conf, gly_corrob_conf, row_pair_conf, dotline_conf,
        hand_ink_conf, sign_conf, dl_conf, cross_conf,
    )
    glyph_soft_only = 1.0 if (gly_soft_conf > 0.0 and other_strong < 35.0) else 0.0

    g_score = 0.0
    if graph_metrics.get("has_abc_convergence"):
        g_score = 100.0
    elif graph_metrics.get("has_composite_transfer"):
        g_score = 80.0
    elif int(graph_metrics.get("max_cluster_layers", 0)) >= 2:
        g_score = min(90.0, 50.0 + 18.0 * int(graph_metrics.get("max_cluster_layers", 0)))
    elif int(graph_metrics.get("edge_count", 0)) >= 1:
        g_score = 35.0

    return {
        "l0_alert_score": round(float(l0_alert_score), 2),
        "l2_score": round(float(l2_score), 2),
        "l3_score": round(float(l3_score), 2),
        "l4_score": round(float(l4_score), 2),
        "l45_score": round(float(l45_score), 2),
        "max_layer_score": round(max_ls, 2),
        "second_layer_score": round(second_ls, 2),
        "firing_layers_count": float(firing_layers),
        "cmfd_max_conf": cmfd_conf,
        "void_bg_max_conf": void_conf,
        "skew_blur_max_conf": skew_conf,
        "prn_defect_max_conf": prn_conf,
        "noise_max_conf": noise_conf,
        "ela_jpeg_max_conf": ela_jpeg_conf,
        "dig_copy_max_conf": dig_conf,
        "glyph_corrob_max_conf": gly_corrob_conf,
        "glyph_soft_only": glyph_soft_only,
        "row_pair_max_conf": row_pair_conf,
        "dotline_max_conf": dotline_conf,
        "hand_ink_max_conf": hand_ink_conf,
        "sign_stamp_max_conf": sign_conf,
        "ai_glyph_or_dl_max_conf": dl_conf,
        "crossdoc_max_conf": cross_conf,
        "graph_corroboration_score": round(g_score, 2),
    }


def feature_dict_to_vector(feat_dict: Dict[str, float]) -> List[float]:
    return [float(feat_dict.get(name, 0.0)) for name in FEATURE_NAMES]
