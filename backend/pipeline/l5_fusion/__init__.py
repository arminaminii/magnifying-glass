"""Layer 5 — Complete Evidence Graph, Calibrated ML Fusion, HITL Recalibration, Rule Engine & Persian Reporter (v0.6)."""
from pathlib import Path
from typing import Any, Dict, List, Optional
from .calibrated_model import CalibratedFusionPredictor, get_fusion_predictor, train_and_save_calibrated_fusion
from .case_aggregator import aggregate_case_verdict
from .evidence_graph import build_evidence_graph
from .features import FEATURE_NAMES, extract_fusion_features, feature_dict_to_vector
from .hitl_recalibrate import collect_hitl_samples, recalibrate_with_safety_gate
from .persian_reporter import build_persian_forensic_report
from .rule_engine import assess_input_quality, evaluate_decision_rules, get_policy_profile

ALERT_RISK_WEIGHTS = {
    "EXIF-THUMB-DIFF": 88.0,
    "PDF-WHITE-OVERLAY": 85.0,
    "PDF-HYBRID-OVERLAY": 65.0,
    "EXT-SPOOF": 60.0,
    "PDF-INCREMENTAL-UPDATE": 58.0,
    "EXIF-EDITOR-DETECTED": 55.0,
    "XMP-ANCESTORS": 45.0,
    "XMP-EDIT-HISTORY": 42.0,
    "PDF-EDITOR-META": 38.0,
    "PDF-DATE-MISMATCH": 32.0,
    "SHA256-DUP": 30.0,
    "PHASH-NEAR-DUP": 28.0,
    "UI-WRAP-01": 10.0,
    "EXIF-MISSING": 6.0,
}


def compute_l0_alert_score(triage_alerts: List[Dict[str, Any]], ui_wrap_detected: bool = False) -> float:
    alert_score = 0.0
    for al in triage_alerts or []:
        code = str(al.get("code", "")).upper()
        w = ALERT_RISK_WEIGHTS.get(code, 5.0)
        if code == "EXIF-MISSING" and ui_wrap_detected:
            w = 0.0
        alert_score = max(alert_score, w) + (0.12 * min(alert_score, w))
    return round(min(98.0, alert_score), 2)


def fuse_page_v06(
    layer_results: List[Dict[str, Any]],
    triage_alerts: List[Dict[str, Any]],
    all_evidences: List[Dict[str, Any]] = None,
    existing_links: List[Dict[str, Any]] = None,
    ui_wrap_detected: bool = False,
    dimensions: Dict[str, int] = None,
    l0_meta: Dict[str, Any] = None,
    geometry_meta: Dict[str, Any] = None,
    existing_layers_manifest: Dict[str, Any] = None,
    crossdoc_result: Dict[str, Any] = None,
    policy_profile: str = "balanced",
    fusion_model_path: Optional[Path] = None,
    audit_seed_key: str = "",
    preset_random_audit: Optional[bool] = None,
) -> Dict[str, Any]:
    geometry_meta = geometry_meta or {}
    layer_by_name = {r.get("layer", f"l_{i}"): r for i, r in enumerate(layer_results or [])}

    l0_score = compute_l0_alert_score(triage_alerts or [], ui_wrap_detected=ui_wrap_detected)
    l2 = layer_by_name.get("l2_classical") or {}
    l3 = layer_by_name.get("l3_deep") or {}
    l4 = layer_by_name.get("l4_doc_specific") or {}
    l45 = crossdoc_result or layer_by_name.get("l4_5_crossdoc") or {}

    l2_score, l2_conf = float(l2.get("score", 0.0)), float(l2.get("confidence", 62.0))
    l3_score, l3_conf = float(l3.get("score", 0.0)), float(l3.get("confidence", 62.0))
    l4_score, l4_conf = float(l4.get("score", 0.0)), float(l4.get("confidence", 64.0))
    l45_score, l45_conf = float(l45.get("score", 0.0)), float(l45.get("confidence", 64.0))

    combined_evidences: List[Dict[str, Any]] = list(all_evidences or [])
    existing_codes = {str(e.get("rule_code", "")) for e in combined_evidences}
    for idx, al in enumerate(triage_alerts or []):
        code = al.get("code", "L0-ALERT")
        if code not in existing_codes:
            sev = al.get("severity", "info")
            combined_evidences.append({
                "id": f"L0-AL-{idx+1}",
                "rule_code": code,
                "layer_name": "combined",
                "severity": sev,
                "confidence": 85.0 if sev in {"high", "critical"} else 65.0,
                "bbox": [],
                "role_in_graph": "standalone",
                "title_fa": code,
                "description_fa": al.get("message_fa", ""),
            })

    graph_out = build_evidence_graph(combined_evidences, existing_links=existing_links or [])

    feat_dict = extract_fusion_features(
        l0_alert_score=l0_score,
        l2_score=l2_score,
        l3_score=l3_score,
        l4_score=l4_score,
        l45_score=l45_score,
        all_evidences=combined_evidences,
        graph_metrics=graph_out["metrics"],
    )
    predictor = get_fusion_predictor(fusion_model_path)
    ml_out = predictor.predict(feat_dict)

    profile = get_policy_profile(policy_profile)
    input_quality = assess_input_quality(
        dimensions=dimensions, l0_meta=l0_meta, ui_wrap_detected=ui_wrap_detected, profile=profile,
    )
    confs = [c for c in (l2_conf, l3_conf, l4_conf, l45_conf) if c > 0]
    base_conf = round(sum(confs) / len(confs), 2) if confs else 64.0

    decision_out = evaluate_decision_rules(
        feat_dict=feat_dict,
        ml_prediction=ml_out,
        all_evidences=combined_evidences,
        graph_metrics=graph_out["metrics"],
        base_confidence=base_conf,
        input_quality=input_quality,
        profile_name=policy_profile,
        audit_seed_key=audit_seed_key,
        preset_random_audit=preset_random_audit,
    )

    layer_scores = {
        "l0_audit": l0_score,
        "l2_classical": round(l2_score, 2),
        "l3_deep": round(l3_score, 2),
        "l4_doc_specific": round(l4_score, 2),
        "l4_5_crossdoc": round(l45_score, 2),
    }

    report_out = build_persian_forensic_report(
        decision_out=decision_out,
        graph_out=graph_out,
        ml_out=ml_out,
        input_quality=input_quality,
        layer_scores=layer_scores,
        all_evidences=combined_evidences,
        geometry_meta=geometry_meta,
    )

    default_manifest = {
        k: {"available": True, "mode": "stub_overlay"}
        for k in ["original", "noise_residual", "noise_variance", "ela", "jpeg_grid", "copy_move", "edge_sharpness", "combined"]
    }
    default_manifest["original"] = {"available": True, "mode": "image"}
    merged_manifest = {**default_manifest, **(existing_layers_manifest or {})}

    return {
        "risk_score": decision_out["risk_score"],
        "confidence_score": decision_out["confidence_score"],
        "decision": decision_out["decision"],
        "random_audit_selected": decision_out["random_audit_selected"],
        "persian_summary": report_out["persian_summary"],
        "forensic_report_fa": report_out["forensic_report_fa"],
        "evidence_graph": {
            "engine": graph_out["engine"],
            "target_clusters": graph_out["target_clusters"],
            "edges": graph_out["edges"],
            "metrics": graph_out["metrics"],
        },
        "new_links": graph_out["new_links"],
        "feature_vector": feat_dict,
        "ml_prediction": ml_out,
        "layer_scores": layer_scores,
        "layers_manifest": merged_manifest,
        "audit_meta": {
            **report_out["audit_trail"],
            "l2_meta": l2.get("meta", {}),
            "l3_meta": l3.get("meta", {}),
            "l4_meta": l4.get("meta", {}),
            "l4_5_meta": l45.get("meta", {}),
        },
    }


fuse_results_v05 = fuse_page_v06
fuse_results_v05_step4a = fuse_page_v06
fuse_results_v04_step3a = fuse_page_v06
fuse_results_v03_step2a = fuse_page_v06
fuse_results_v02 = fuse_page_v06
