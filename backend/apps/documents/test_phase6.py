from datetime import date
from django.test import SimpleTestCase
from apps.api.exporters import render_printable_html_report, sign_forensic_dossier, verify_forensic_dossier
from pipeline.l4_5_crossdoc.phase8_hook import (
    evaluate_phase8_hook,
    jalali_to_gregorian,
    parse_flexible_date,
    validate_iranian_national_id,
)


class Phase6HardeningExportAndPhase8Tests(SimpleTestCase):
    def test_signed_json_dossier_tamper_evidence_and_printable_html(self):
        dossier = {
            "page_id": "11111111-2222-3333-4444-555555555555",
            "sha256_hash": "a" * 64,
            "risk_score": 96.5,
            "confidence_score": 89.0,
            "decision": "high_risk",
            "decision_label_fa": "ریسک بالا (مشکوک به دستکاری)",
            "persian_summary": "فرضیه ترکیبی A+B→C شناسایی شد.",
            "forensic_report_fa": {
                "abc_hypotheses_fa": ["فرضیه ترکیبی A+B→C در ناحیه [150, 252 → 306, 348]"],
                "layer_breakdown_fa": [{"layer_key": "l2_classical", "layer_title_fa": "لایه ۲", "score": 90.0}],
                "disclaimers_fa": [],
            },
            "evidences": [{"rule_code": "CMFD-DENSE-01", "severity": "critical", "confidence": 91.0, "bbox": [150, 252, 306, 348], "title_fa": "وصله کپی", "description_fa": "شرح"}],
            "audit_meta": {"pipeline_version": "0.7.0", "policy_profile": "balanced", "input_quality": {"quality_score": 95}},
        }
        secret = "test-hmac-secret-key"
        signed = sign_forensic_dossier(dossier, secret_key=secret)
        ok, reason = verify_forensic_dossier(signed, secret_key=secret)
        self.assertTrue(ok, reason)

        # Mutate 1 digit in risk_score -> tamper MUST be caught!
        tampered = {**signed, "risk_score": 12.0}
        ok2, reason2 = verify_forensic_dossier(tampered, secret_key=secret)
        self.assertFalse(ok2)
        self.assertEqual(reason2, "content_sha256_mismatch")

        html_out = render_printable_html_report(signed)
        self.assertIn("گزارش کارشناسی بررسی اصالت سند", html_out)
        self.assertIn(signed["integrity_seal"]["hmac_signature"], html_out)

    def test_phase8_dormant_by_default_and_active_when_enabled(self):
        off = evaluate_phase8_hook(enabled=False, payload={"declared_total": 999999, "line_items": [100]})
        self.assertFalse(off["enabled"])
        self.assertEqual(off["evidences"], [])

        # Jalali conversion accuracy check: 1405/01/01 == 2026-03-21
        self.assertEqual(jalali_to_gregorian(1405, 1, 1), date(2026, 3, 21))
        parsed_fa = parse_flexible_date("۱۴۰۵/۰۲/۱۴")
        self.assertIsNotNone(parsed_fa)
        self.assertEqual(parsed_fa[1], 1405)

        # Valid vs Invalid Iranian National ID (Mod-11)
        self.assertTrue(validate_iranian_national_id("0013542419"))
        self.assertFalse(validate_iranian_national_id("0013542418"))
        self.assertFalse(validate_iranian_national_id("1111111111"))

        # Full Phase 8 contradiction check (chronology + EDD + year + math sum + national ID)
        res = evaluate_phase8_hook(
            enabled=True,
            reference_today=date(2026, 12, 21),
            payload={
                "issue_date": "1405/09/10",
                "case_code": "1402-99812",
                "admission_date": "1405/09/15",
                "discharge_date": "1405/09/10",
                "ultrasound_date": "1405/08/01",
                "edd_date": "1407/02/01",
                "line_items": [{"qty": 2, "unit_price": 150000}, {"amount": 200000}],
                "discount": 50000,
                "tax": 0,
                "declared_total": 950000,  # True total is 450,000!
                "national_id": "0013542418",
            },
        )
        codes = {e["rule_code"] for e in res["evidences"]}
        self.assertTrue({"P8-TEMPORAL-01", "P8-EDD-MISMATCH-01", "P8-YEAR-MISMATCH-01", "P8-MATH-SUM-01", "P8-NATIONAL-ID-01"}.issubset(codes), codes)
