from django.test import SimpleTestCase
from pipeline.l4_5_crossdoc import run_l4_5_crossdoc
from synthetic_lab.crossdoc_suite import run_crossdoc_regression_suite
from synthetic_lab.generator import generate_benign_clean_scan


class Phase4BCrossDocRegistryTests(SimpleTestCase):
    def test_crossdoc_regression_suite_all_pass(self):
        report = run_crossdoc_regression_suite()
        m = report["metrics"]
        self.assertEqual(m["precision"], 1.0, report)
        self.assertEqual(m["recall"], 1.0, report)
        self.assertEqual(m["false_positive_rate"], 0.0, report)
        for rec in report["records"]:
            self.assertTrue(rec["expected_rule_hit"], rec)

    def test_missing_auth_presence_check_respects_mandatory_flag(self):
        sample = generate_benign_clean_scan()
        res_soft = run_l4_5_crossdoc(sample.file_bytes, require_stamp_or_signature=False)
        self.assertIn("MISSING-AUTH-01", {e["rule_code"] for e in res_soft["evidences"]})
        self.assertLess(res_soft["score"], 30.0)

        res_strict = run_l4_5_crossdoc(sample.file_bytes, require_stamp_or_signature=True)
        self.assertGreaterEqual(res_strict["score"], 45.0)
