"""Engineering Rule #3 — Measure Before Accepting Speed Optimizations.

Compares `full_audit` vs `fast_scan` (Cascade) on the full 21-scenario single-document
regression suite (including micro-forgeries: DIG-COPY, GLYPH, PRN-DEFECT, AI-GLYPH, A+B->C).
Reports Recall, Micro-Forgery Recall, Precision, F1, FPR, NPV, and Avg Latency.
Automatically rejects any optimization (`gate_passed=False`) if Recall or Micro-Recall drops!
"""
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT))

from pipeline.l0_audit import run_l0_audit
from pipeline.l1_docsplit import run_l1_docsplit
from pipeline.l2_classical import run_l2_classical
from pipeline.l3_deep import run_l3_deep
from pipeline.l4_doc_specific import run_l4_doc_specific
from pipeline.l5_fusion import fuse_page_v06
from synthetic_lab.generator import build_regression_suite

MICRO_FORGERY_NAMES = {
    "tamper_dig_copy_ring",
    "tamper_glyph_homoglyph_corroborated",
    "tamper_same_thickness_homoglyph",
    "tamper_printer_defect_swap",
    "tamper_ai_glyph_melt",
    "tamper_abc_combined_forgery",
}


def _eval_mode(mode: str, fusion_model_path: Path = None) -> Dict:
    samples = build_regression_suite()
    tp = fp = tn = fn = 0
    micro_tp = micro_fn = 0
    total_ms = 0.0
    for sample in samples:
        t0 = time.perf_counter()
        l0 = run_l0_audit(sample.file_bytes, sample.filename, declared_mime=sample.mime_type)
        page = run_l1_docsplit(sample.file_bytes, detected_mime=l0["detected_mime"], generate_dewarp_preview=False)[0]
        l0_jpeg = l0["meta"].get("jpeg") or {}
        is_jpeg = bool(l0_jpeg.get("is_jpeg") or l0["detected_mime"] == "image/jpeg")
        est_q = (l0_jpeg.get("dqt") or {}).get("estimated_quality") or 90
        skew = float((page.get("geometry") or {}).get("global_skew_deg") or 0.0)

        l2 = run_l2_classical(
            raw_bytes=page["raw_bytes"],
            med_roi_masks=page.get("med_roi_masks") or [],
            is_jpeg=is_jpeg,
            recompress_quality=max(75, min(95, int(est_q))),
            global_skew_deg=skew,
            cascade_mode=mode,
        )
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
            fusion_model_path=fusion_model_path,
        )
        total_ms += (time.perf_counter() - t0) * 1000.0
        pred = fused["decision"] in {"high_risk", "warning"}
        if sample.is_tampered and pred:
            tp += 1
            if sample.name in MICRO_FORGERY_NAMES:
                micro_tp += 1
        elif sample.is_tampered and not pred:
            fn += 1
            if sample.name in MICRO_FORGERY_NAMES:
                micro_fn += 1
        elif not sample.is_tampered and pred:
            fp += 1
        else:
            tn += 1

    precision = round(tp / max(1, tp + fp), 4)
    recall = round(tp / max(1, tp + fn), 4)
    micro_recall = round(micro_tp / max(1, micro_tp + micro_fn), 4)
    f1 = round(2 * precision * recall / max(1e-6, precision + recall), 4)
    fpr = round(fp / max(1, fp + tn), 4)
    npv = round(tn / max(1, tn + fn), 4)
    return {
        "mode": mode,
        "precision": precision,
        "recall": recall,
        "micro_forgery_recall": micro_recall,
        "f1": f1,
        "fpr": fpr,
        "npv": npv,
        "avg_latency_ms": round(total_ms / max(1, len(samples)), 1),
    }


def run_benchmark_gate(fusion_model_path: Path = None) -> Dict:
    full_m = _eval_mode("full_audit", fusion_model_path)
    fast_m = _eval_mode("fast_scan", fusion_model_path)
    # Strict engineering rule: reject if overall OR micro-forgery recall drops!
    gate_passed = (fast_m["recall"] >= full_m["recall"]) and (fast_m["micro_forgery_recall"] >= full_m["micro_forgery_recall"])
    speedup_pct = round((full_m["avg_latency_ms"] - fast_m["avg_latency_ms"]) / max(1.0, full_m["avg_latency_ms"]) * 100.0, 2)
    return {
        "full_audit": full_m,
        "fast_scan": fast_m,
        "speedup_pct": speedup_pct,
        "gate_passed": gate_passed,
    }


if __name__ == "__main__":
    mpath = REPO_ROOT / "weights" / "fusion_model.joblib"
    print(json.dumps(run_benchmark_gate(mpath if mpath.is_file() else None), indent=2, ensure_ascii=False))
