from django.test import SimpleTestCase
from pipeline.l2_classical import run_l2_classical
from synthetic_lab.generator import (
    generate_benign_clean_scan,
    generate_benign_digital_white,
    generate_tamper_printer_defect,
    generate_tamper_skew_blur,
    generate_tamper_void_bg,
)


class Phase2BRealWorldForensicsTests(SimpleTestCase):
    def test_void_bg_detects_whiteout_and_ignores_clean_digital_white(self):
        tampered = generate_tamper_void_bg()
        res_t = run_l2_classical(tampered.file_bytes, is_jpeg=False)
        self.assertIn("VOID-BG-01", {e["rule_code"] for e in res_t["evidences"]})

        benign = generate_benign_digital_white()
        res_b = run_l2_classical(benign.file_bytes, is_jpeg=False)
        self.assertNotIn("VOID-BG-01", {e["rule_code"] for e in res_b["evidences"]})

    def test_printer_defect_detects_swapped_row(self):
        sample = generate_tamper_printer_defect()
        res = run_l2_classical(sample.file_bytes, is_jpeg=False)
        self.assertIn("PRN-DEFECT-01", {e["rule_code"] for e in res["evidences"]})

    def test_skew_blur_detects_digital_text_on_tilted_blurry_letterhead(self):
        sample = generate_tamper_skew_blur()
        res = run_l2_classical(sample.file_bytes, is_jpeg=False, global_skew_deg=-2.5)
        self.assertIn("SKEW-BLUR-01", {e["rule_code"] for e in res["evidences"]})

    def test_benign_clean_scan_has_no_false_positives(self):
        sample = generate_benign_clean_scan()
        res = run_l2_classical(sample.file_bytes, is_jpeg=True)
        self.assertEqual(res["evidences"], [])
