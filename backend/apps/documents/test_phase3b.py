from django.test import SimpleTestCase
from pipeline.l4_doc_specific import run_l4_doc_specific
from synthetic_lab.generator import (
    generate_benign_bw_physical_stamp,
    generate_tamper_dotline_erased,
    generate_tamper_hand_ink_two_pens,
    generate_tamper_sign_cutout_halo,
)


class Phase3BNoOCRDocSpecificTests(SimpleTestCase):
    def test_dotline_detects_erased_dotted_line(self):
        sample = generate_tamper_dotline_erased()
        res = run_l4_doc_specific(sample.file_bytes)
        self.assertIn("DOTLINE-01", {e["rule_code"] for e in res["evidences"]})

    def test_hand_ink_detects_second_pen_in_lab_space(self):
        sample = generate_tamper_hand_ink_two_pens()
        res = run_l4_doc_specific(sample.file_bytes)
        self.assertIn("HAND-INK-01", {e["rule_code"] for e in res["evidences"]})

    def test_sign_stamp_detects_cutout_and_respects_bw_physical_stamp(self):
        tampered = generate_tamper_sign_cutout_halo()
        res_t = run_l4_doc_specific(tampered.file_bytes)
        codes_t = {e["rule_code"] for e in res_t["evidences"]}
        self.assertTrue({"SIGN-01", "SIGN-03", "SIGN-10"} & codes_t)

        benign = generate_benign_bw_physical_stamp()
        res_b = run_l4_doc_specific(benign.file_bytes)
        codes_b = {e["rule_code"] for e in res_b["evidences"]}
        self.assertFalse({"SIGN-01", "SIGN-03", "SIGN-04", "SIGN-10"} & codes_b)
