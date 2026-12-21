"""Two-Speed Cascade Router (Engineering Rule #1: Speed Without Sacrificing Recall).

Routes every document cleanly into one of two execution modes:
- `full_audit`: Full resolution + all deep/classical/rotated/resampling/registry checks.
  ALWAYS enforced for:
    * Any L0 triage alert (significant) or UI-wrap screenshot
    * High-value claims (claim_amount >= high_value_threshold)
    * Anti-evasion random audit sample (10-15% of apparently clean docs)
    * Any document where fast screening detects ANY soft or strong anomaly
- `fast_scan`: Skips only the heaviest optional secondary sweeps (e.g. rotated CMFD & resampling FFT)
  while preserving full resolution on micro-forgery detectors (DIG-COPY, GLYPH, PRN-DEFECT, AI-GLYPH).
"""
from typing import Any, Dict, List, Tuple


def decide_cascade_mode(
    triage_alerts: List[Dict[str, Any]] = None,
    ui_wrap_detected: bool = False,
    claim_amount: float = 0.0,
    high_value_threshold: float = 50_000_000.0,
    random_audit_selected: bool = False,
    fast_screen_score: float = 0.0,
    fast_screen_evidence_count: int = 0,
    low_input_quality: bool = False,
) -> Tuple[str, List[str]]:
    reasons: List[str] = []
    sig_alerts = [a for a in (triage_alerts or []) if a.get("severity") in {"medium", "high", "critical"}]
    if sig_alerts:
        reasons.append("l0_triage_alert")
    if ui_wrap_detected:
        reasons.append("ui_wrap_detected")
    if float(claim_amount or 0.0) >= float(high_value_threshold):
        reasons.append("high_value_claim")
    if random_audit_selected:
        reasons.append("random_anti_evasion_audit")
    if float(fast_screen_score or 0.0) >= 22.0 or int(fast_screen_evidence_count or 0) > 0:
        reasons.append("fast_screen_anomaly")
    if low_input_quality:
        reasons.append("low_input_quality")

    if reasons:
        return "full_audit", reasons
    return "fast_scan", ["clean_low_value_candidate"]
