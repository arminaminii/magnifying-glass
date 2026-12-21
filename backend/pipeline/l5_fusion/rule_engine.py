"""Layer 5.3 — Decoupled Rule Engine & Organizational Decision Policy."""
from dataclasses import asdict, dataclass
import hashlib
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class PolicyProfile:
    name: str
    high_risk_threshold: float
    warning_threshold: float
    low_confidence_threshold: float
    min_resolution_px: int
    low_jpeg_quality_cutoff: int
    random_audit_rate: float
    homoglyph_only_risk_cap: float
    ml_weight: float
    heuristic_weight: float


POLICY_PROFILES: Dict[str, PolicyProfile] = {
    "balanced": PolicyProfile("balanced", 68.0, 38.0, 46.0, 260, 65, 0.12, 28.0, 0.55, 0.45),
    "strict_high_value": PolicyProfile("strict_high_value", 58.0, 32.0, 52.0, 320, 70, 0.18, 30.0, 0.50, 0.50),
    "fast_triage": PolicyProfile("fast_triage", 74.0, 45.0, 42.0, 220, 60, 0.10, 26.0, 0.60, 0.40),
}

HARD_OVERRIDE_RULES = {
    "EXIF-THUMB-DIFF": 94.0,
    "PDF-WHITE-OVERLAY": 90.0,
    "CROSS-STAMP-CLONE-01": 94.0,
}

SOFT_ONLY_RULES = {
    "GLY-02", "GLY-03", "MISSING-AUTH-01", "EXIF-MISSING",
    "UI-WRAP-01", "JPEG-DQT-CUSTOM", "JPEG-LOW-QUALITY",
    "C2PA-PRESENT", "BENFORD-DCT-01", "DEMO-FIXTURE",
}


def get_policy_profile(profile_name: str = "balanced") -> PolicyProfile:
    return POLICY_PROFILES.get((profile_name or "balanced").strip().lower(), POLICY_PROFILES["balanced"])


def assess_input_quality(
    dimensions: Dict[str, int] = None,
    l0_meta: Dict[str, Any] = None,
    ui_wrap_detected: bool = False,
    profile: PolicyProfile = POLICY_PROFILES["balanced"],
) -> Dict[str, Any]:
    dims = dimensions or {}
    w, h = int(dims.get("width") or 0), int(dims.get("height") or 0)
    min_side = min(w, h) if (w > 0 and h > 0) else 0
    l0_jpeg = (l0_meta or {}).get("jpeg") or {}
    est_q = (l0_jpeg.get("dqt") or {}).get("estimated_quality")

    penalties: List[str] = []
    quality_score = 100.0
    if 0 < min_side < profile.min_resolution_px:
        quality_score -= 42.0
        penalties.append(f"very_low_resolution:{w}x{h}")
    elif 0 < min_side < int(profile.min_resolution_px * 1.4):
        quality_score -= 16.0
        penalties.append(f"moderate_low_resolution:{w}x{h}")

    if est_q is not None and int(est_q) <= profile.low_jpeg_quality_cutoff:
        quality_score -= 32.0
        penalties.append(f"heavy_jpeg_compression:Q{est_q}")
    elif est_q is not None and int(est_q) <= profile.low_jpeg_quality_cutoff + 8:
        quality_score -= 12.0
        penalties.append(f"medium_jpeg_compression:Q{est_q}")

    if ui_wrap_detected:
        quality_score -= 18.0
        penalties.append("ui_wrap_screenshot")

    quality_score = max(10.0, min(100.0, round(quality_score, 2)))
    return {
        "quality_score": quality_score,
        "severely_degraded": quality_score < 52.0,
        "penalties": penalties,
        "dimensions": {"width": w, "height": h},
        "estimated_jpeg_quality": est_q,
    }


def _deterministic_audit_sample(seed_key: str, rate: float) -> bool:
    if rate <= 0.0:
        return False
    if rate >= 1.0:
        return True
    digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
    return (int.from_bytes(digest[:4], "big") / float(0xFFFFFFFF)) < rate


def evaluate_decision_rules(
    feat_dict: Dict[str, float],
    ml_prediction: Dict[str, Any],
    all_evidences: List[Dict[str, Any]],
    graph_metrics: Dict[str, Any],
    base_confidence: float,
    input_quality: Dict[str, Any],
    profile_name: str = "balanced",
    audit_seed_key: str = "",
    preset_random_audit: Optional[bool] = None,
) -> Dict[str, Any]:
    profile = get_policy_profile(profile_name)
    fired_codes = {str(e.get("rule_code", "")).upper() for e in (all_evidences or [])}
    strong_codes = [c for c in fired_codes if c and c not in SOFT_ONLY_RULES]

    dom = feat_dict.get("max_layer_score", 0.0)
    sec = feat_dict.get("second_layer_score", 0.0)
    g_score = feat_dict.get("graph_corroboration_score", 0.0)
    heuristic_score = dom + (0.16 * sec if sec >= 25.0 else 0.0) + (0.12 * g_score if dom >= 35.0 else 0.0)
    heuristic_score = min(99.0, max(4.0 if not fired_codes else 0.0, round(heuristic_score, 2)))

    ml_score = float(ml_prediction.get("ml_risk_score", heuristic_score))
    if ml_prediction.get("engine") == "deterministic_fallback":
        blended_risk = heuristic_score
    else:
        blended_risk = round(profile.ml_weight * ml_score + profile.heuristic_weight * heuristic_score, 2)

    triggered_rules: List[str] = []
    for code, floor_score in HARD_OVERRIDE_RULES.items():
        if code in fired_codes:
            blended_risk = max(blended_risk, floor_score)
            triggered_rules.append(f"HARD_OVERRIDE:{code}")

    if graph_metrics.get("has_abc_convergence"):
        blended_risk = max(blended_risk, 95.0)
        triggered_rules.append("HARD_OVERRIDE:ABC_CONVERGENCE")
    elif graph_metrics.get("has_composite_transfer"):
        blended_risk = max(blended_risk, 86.0)
        triggered_rules.append("BOOST:COMPOSITE_TRANSFER")

    only_soft_cues = (len(strong_codes) == 0)
    if only_soft_cues and blended_risk > profile.homoglyph_only_risk_cap:
        blended_risk = min(blended_risk, profile.homoglyph_only_risk_cap)
        triggered_rules.append("GUARDRAIL:SOFT_CUES_ONLY_CAPPED")

    risk_score = round(min(99.0, max(0.0, blended_risk)), 2)

    q_score = float(input_quality.get("quality_score", 100.0))
    conf = float(base_confidence)
    if q_score < 100.0:
        conf -= (100.0 - q_score) * 0.55

    firing_layers = int(feat_dict.get("firing_layers_count", 0))
    if graph_metrics.get("has_abc_convergence"):
        conf += 18.0
    elif int(graph_metrics.get("corroborated_clusters", 0)) >= 1 or firing_layers >= 2:
        conf += 12.0
    elif len(strong_codes) >= 1:
        conf += 6.0

    disagreement = abs(ml_score - heuristic_score)
    if disagreement >= 32.0 and not only_soft_cues and not any(r.startswith("HARD_OVERRIDE:") for r in triggered_rules):
        conf -= 18.0
        triggered_rules.append(f"CONFLICT:ML_VS_HEURISTIC({disagreement:.1f})")

    confidence_score = round(min(98.0, max(18.0, conf)), 2)

    has_hard_override = any(r.startswith("HARD_OVERRIDE:") for r in triggered_rules)
    if has_hard_override:
        decision = "high_risk"
    elif (
        confidence_score < profile.low_confidence_threshold
        or (input_quality.get("severely_degraded") and risk_score < profile.high_risk_threshold)
    ):
        decision = "review_low_confidence"
        triggered_rules.append("ROUTE:HUMAN_REVIEW_LOW_CONFIDENCE")
    elif risk_score >= profile.high_risk_threshold:
        decision = "high_risk"
    elif risk_score >= profile.warning_threshold:
        decision = "warning"
    else:
        decision = "low_risk"

    random_audit = False
    if decision == "low_risk":
        if preset_random_audit is not None:
            random_audit = bool(preset_random_audit)
        elif audit_seed_key:
            random_audit = _deterministic_audit_sample(audit_seed_key, profile.random_audit_rate)
        if random_audit:
            triggered_rules.append("ANTI_EVASION:RANDOM_AUDIT_SELECTED")

    return {
        "risk_score": risk_score,
        "confidence_score": confidence_score,
        "decision": decision,
        "random_audit_selected": random_audit,
        "policy_profile": profile.name,
        "thresholds": asdict(profile),
        "heuristic_score": heuristic_score,
        "ml_score": ml_score,
        "triggered_rules": triggered_rules,
        "strong_rule_count": len(strong_codes),
        "only_soft_cues": only_soft_cues,
    }
