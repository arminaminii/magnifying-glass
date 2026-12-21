"""CLI Runner for the Full End-to-End Synthetic Regression Suite (L0 -> L1 -> L2 -> L3 -> L4 -> L5)."""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT))

from pipeline.l0_audit import run_l0_audit
from pipeline.l1_docsplit import run_l1_docsplit
from pipeline.l2_classical import run_l2_classical
from pipeline.l3_deep import run_l3_deep
from pipeline.l4_doc_specific import run_l4_doc_specific
from pipeline.l5_fusion import fuse_page_v06
from synthetic_lab.generator import build_regression_suite, generate_low_conf_severely_degraded


def run_suite(fusion_model_path: Optional[Path] = None, policy_profile: str = "balanced") -> dict:
    samples = build_regression_suite()
    records = []
    tp = fp = tn = fn = 0
    total_ms = 0.0

    for sample in samples:
        t0 = time.perf_counter()
        l0 = run_l0_audit(sample.file_bytes, sample.filename, declared_mime=sample.mime_type)
        page = run_l1_docsplit(sample.file_bytes, detected_mime=l0["detected_mime"], generate_dewarp_preview=False)[0]
        l0_jpeg = l0["meta"].get("jpeg") or {}
        is_jpeg = bool(l0_jpeg.get("is_jpeg") or l0["detected_mime"] == "image/jpeg")
        est_q = (l0_jpeg.get("dqt") or {}).get("estimated_quality") or 90
        skew = float((page.get("geometry") or {}).get("global_skew_deg") or 0.0)

        l2 = run_l2_classical(raw_bytes=page["raw_bytes"], med_roi_masks=page.get("med_roi_masks") or [], is_jpeg=is_jpeg, recompress_quality=max(75, min(95, int(est_q))), global_skew_deg=skew)
        l3 = run_l3_deep(raw_bytes=page["raw_bytes"], is_jpeg=is_jpeg, med_roi_masks=page.get("med_roi_masks") or [], backend_mode="local_stub")
        l4 = run_l4_doc_specific(raw_bytes=page["raw_bytes"], med_roi_masks=page.get("med_roi_masks") or [])
        all_evs = l2["evidences"] + l3["evidences"] + l4["evidences"]
        all_links = l2.get("links", []) + l4.get("links", [])

        fused = fuse_page_v06(
            layer_results=[
                {"layer": "l2_classical", "score": l2["score"], "confidence": l2["confidence"], "evidence_count": len(l2["evidences"]), "meta": l2["meta"]},
                {"layer": "l3_deep", "score": l3["score"], "confidence": l3["confidence"], "evidence_count": len(l3["evidences"]), "meta": l3["meta"]},
                {"layer": "l4_doc_specific", "score": l4["score"], "confidence": l4["confidence"], "evidence_count": len(l4["evidences"]), "meta": l4["meta"]},
            ],
            triage_alerts=l0["triage_alerts"],
            all_evidences=all_evs,
            existing_links=all_links,
            ui_wrap_detected=l0["ui_wrap_detected"],
            dimensions={"width": page["width"], "height": page["height"]},
            l0_meta=l0["meta"],
            geometry_meta=page.get("geometry") or {},
            policy_profile=policy_profile,
            fusion_model_path=fusion_model_path,
            audit_seed_key=sample.name,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        total_ms += elapsed_ms

        fired_rules = sorted({e["rule_code"] for e in all_evs})
        predicted_tampered = fused["decision"] in {"high_risk", "warning"}

        if sample.is_tampered and predicted_tampered:
            tp += 1; outcome = "TP"
        elif sample.is_tampered and not predicted_tampered:
            fn += 1; outcome = "FN"
        elif not sample.is_tampered and predicted_tampered:
            fp += 1; outcome = "FP"
        else:
            tn += 1; outcome = "TN"

        rule_hit = True if not sample.expected_rules else any(r in fired_rules for r in sample.expected_rules)
        g_metrics = fused["evidence_graph"]["metrics"]

        records.append({
            "name": sample.name,
            "is_tampered": sample.is_tampered,
            "predicted_tampered": predicted_tampered,
            "outcome": outcome,
            "decision": fused["decision"],
            "risk_score": fused["risk_score"],
            "confidence_score": fused["confidence_score"],
            "fusion_engine": fused["ml_prediction"]["engine"],
            "has_abc_convergence": g_metrics["has_abc_convergence"],
            "abc_hypotheses_count": len(fused["forensic_report_fa"].get("abc_hypotheses_fa") or []),
            "fired_rules": fired_rules,
            "expected_any_of": sample.expected_rules,
            "expected_rule_hit": rule_hit,
            "elapsed_ms": elapsed_ms,
        })

    low_sample = generate_low_conf_severely_degraded()
    l0_low = run_l0_audit(low_sample.file_bytes, low_sample.filename, declared_mime=low_sample.mime_type)
    sp_low = run_l1_docsplit(low_sample.file_bytes, detected_mime=l0_low["detected_mime"], generate_dewarp_preview=False)[0]
    fused_low = fuse_page_v06(
        layer_results=[{"layer": "l2_classical", "score": 4.0, "confidence": 55.0}, {"layer": "l3_deep", "score": 0.0, "confidence": 55.0}, {"layer": "l4_doc_specific", "score": 0.0, "confidence": 55.0}],
        triage_alerts=l0_low["triage_alerts"],
        all_evidences=[],
        ui_wrap_detected=l0_low["ui_wrap_detected"],
        dimensions={"width": sp_low["width"], "height": sp_low["height"]},
        l0_meta=l0_low["meta"],
        policy_profile=policy_profile,
        fusion_model_path=fusion_model_path,
    )

    precision = round(tp / max(1, tp + fp), 4)
    recall = round(tp / max(1, tp + fn), 4)
    f1 = round(2 * precision * recall / max(1e-6, precision + recall), 4)
    fpr = round(fp / max(1, fp + tn), 4)

    return {
        "suite_version": "0.6.0",
        "metrics": {
            "total": len(samples), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1, "false_positive_rate": fpr,
            "avg_latency_ms": round(total_ms / max(1, len(samples)), 1),
        },
        "low_confidence_check": {
            "name": low_sample.name,
            "decision": fused_low["decision"],
            "confidence_score": fused_low["confidence_score"],
            "quality_score": fused_low["audit_meta"]["input_quality"]["quality_score"],
            "passed": fused_low["decision"] == "review_low_confidence",
        },
        "records": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run DocForensics Synthetic Regression Suite")
    parser.add_argument("--model", default=str(REPO_ROOT / "weights" / "fusion_model.joblib"))
    parser.add_argument("--policy", default="balanced", choices=["balanced", "strict_high_value", "fast_triage"])
    args = parser.parse_args()
    mpath = Path(args.model)
    report = run_suite(fusion_model_path=mpath if mpath.is_file() else None, policy_profile=args.policy)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    m = report["metrics"]
    print(f"\nSUMMARY: Precision={m['precision']:.2%} | Recall={m['recall']:.2%} | F1={m['f1']:.2%} | FPR={m['false_positive_rate']:.2%} | LowConf={report['low_confidence_check']['passed']} | Avg={m['avg_latency_ms']} ms/doc")
