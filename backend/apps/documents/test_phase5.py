import tempfile
from pathlib import Path
import numpy as np
from django.test import SimpleTestCase
from apps.api.metrics import build_prometheus_metrics_text
from pipeline.l5_fusion import (
    FEATURE_NAMES,
    aggregate_case_verdict,
    fuse_page_v06,
    get_fusion_predictor,
    recalibrate_with_safety_gate,
    train_and_save_calibrated_fusion,
)


class Phase5FusionHITLAndProductionTests(SimpleTestCase):
    def test_evidence_graph_abc_convergence_and_orientation_disambiguation(self):
        # Deliberately pass BG-COPY-01 (source_bg) on the destination box so graph disambiguates A <-> C!
        evidences = [
            {"id": "EV-1", "rule_code": "BG-COPY-01", "severity": "high", "confidence": 88.0, "bbox": [150, 252, 306, 348], "role_in_graph": "source_bg", "linked_group_id": "G1"},
            {"id": "EV-2", "rule_code": "CMFD-DENSE-01", "severity": "critical", "confidence": 90.0, "bbox": [40, 420, 196, 516], "role_in_graph": "target", "linked_group_id": "G1"},
            {"id": "EV-B", "rule_code": "DIG-COPY-01", "severity": "high", "confidence": 87.0, "bbox": [168, 80, 198, 118], "role_in_graph": "source_digit", "linked_group_id": "G2"},
            {"id": "EV-C2", "rule_code": "DIG-COPY-02", "severity": "critical", "confidence": 89.0, "bbox": [262, 274, 292, 312], "role_in_graph": "target", "linked_group_id": "G2"},
            {"id": "EV-C3", "rule_code": "DOTLINE-01", "severity": "high", "confidence": 85.0, "bbox": [155, 290, 300, 320], "role_in_graph": "target"},
        ]
        links = [
            {"source_id": "EV-1", "target_id": "EV-2", "relation_label": "کپی زمینه", "confidence": 88.0},
            {"source_id": "EV-B", "target_id": "EV-C2", "relation_label": "انتقال رقم (B→C)", "confidence": 87.0},
        ]
        fused = fuse_page_v06(
            layer_results=[{"layer": "l2_classical", "score": 89.0, "confidence": 86.0}, {"layer": "l4_doc_specific", "score": 90.0, "confidence": 88.0}],
            triage_alerts=[],
            all_evidences=evidences,
            existing_links=links,
            dimensions={"width": 520, "height": 560},
        )
        self.assertTrue(fused["evidence_graph"]["metrics"]["has_abc_convergence"])
        self.assertEqual(fused["decision"], "high_risk")
        self.assertGreaterEqual(fused["risk_score"], 95.0)
        self.assertIn("A+B→C", fused["forensic_report_fa"]["abc_hypotheses_fa"][0])

    def test_soft_homoglyph_guardrail_and_low_confidence_abstention(self):
        soft_ev = [{"id": "S1", "rule_code": "GLY-02", "severity": "low", "confidence": 60.0, "bbox": [50, 50, 70, 80], "role_in_graph": "standalone"}]
        fused_soft = fuse_page_v06(
            layer_results=[{"layer": "l4_doc_specific", "score": 65.0, "confidence": 65.0}],
            triage_alerts=[],
            all_evidences=soft_ev,
            dimensions={"width": 800, "height": 1000},
        )
        self.assertEqual(fused_soft["decision"], "low_risk")
        self.assertLessEqual(fused_soft["risk_score"], 28.0)

        fused_low = fuse_page_v06(
            layer_results=[{"layer": "l2_classical", "score": 12.0, "confidence": 55.0}],
            triage_alerts=[{"code": "UI-WRAP-01", "severity": "info", "message_fa": "screenshot"}],
            all_evidences=[],
            ui_wrap_detected=True,
            dimensions={"width": 180, "height": 200},
            l0_meta={"jpeg": {"dqt": {"estimated_quality": 45}}},
        )
        self.assertEqual(fused_low["decision"], "review_low_confidence")

    def test_hitl_recalibration_safety_gate_and_promotion(self):
        rng = np.random.default_rng(13)
        X_base = np.zeros((40, len(FEATURE_NAMES)), dtype=np.float64)
        y_base = np.array([0] * 20 + [1] * 20, dtype=np.int32)
        w_base = np.ones(40, dtype=np.float64)
        X_base[:20, 0] = rng.uniform(0, 12, 20)
        X_base[20:, 1] = rng.uniform(70, 95, 20)
        X_base[20:, 5] = X_base[20:, 1]
        X_base[20:, 7] = 2.0

        feedbacks = []
        for i in range(8):
            fv = {k: 0.0 for k in FEATURE_NAMES}
            fv["l0_alert_score"] = 6.0
            feedbacks.append({"verdict": "false_positive" if i < 4 else "benign_legitimate", "feature_vector": fv})
        for i in range(8):
            fv = {k: 0.0 for k in FEATURE_NAMES}
            fv["l2_score"] = 85.0
            fv["max_layer_score"] = 85.0
            fv["firing_layers_count"] = 2.0
            feedbacks.append({"verdict": "confirmed_forgery", "feature_vector": fv})

        with tempfile.TemporaryDirectory() as td:
            active_p = Path(td) / "fusion.joblib"
            cand_p = Path(td) / "fusion.cand.joblib"
            train_and_save_calibrated_fusion(X_base, y_base, active_p)
            res = recalibrate_with_safety_gate(
                X_base=X_base, y_base=y_base, w_base=w_base,
                feedback_records=feedbacks,
                active_model_path=active_p, candidate_model_path=cand_p,
                min_hitl_samples=12,
            )
            self.assertTrue(res["promoted"], res)
            self.assertEqual(res["hitl_samples_used"], 16)
            pred = get_fusion_predictor(active_p)
            self.assertTrue(pred.is_ml_active)

    def test_prometheus_metrics_and_case_aggregator(self):
        txt = build_prometheus_metrics_text(
            total_subs=100, failed_subs=1, completed_pages=120,
            avg_risk=24.5, avg_conf=81.2,
            by_decision={"low_risk": 95, "high_risk": 25},
            fb_counts={"confirmed_forgery": 18, "false_positive": 2},
        )
        self.assertIn("docforensics_submissions_total 100", txt)
        self.assertIn("docforensics_hitl_false_positive_rate 0.1", txt)

        agg = aggregate_case_verdict([
            {"risk_score": 10.0, "decision": "low_risk", "has_abc_convergence": False},
            {"risk_score": 95.0, "decision": "high_risk", "has_abc_convergence": True},
        ])
        self.assertEqual(agg["case_decision"], "high_risk")
        self.assertIn("CASE-ABC-CONVERGENCE", {a["code"] for a in agg["case_alerts"]})
