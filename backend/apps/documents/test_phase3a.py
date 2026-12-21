from django.test import SimpleTestCase
from pipeline.l4_doc_specific import run_l4_doc_specific
from synthetic_lab.generator import (
    generate_benign_repeated_digits,
    generate_tamper_dig_copy_ring,
    generate_tamper_glyph_homoglyph_corroborated,
    generate_tamper_row_pair_swap,
)


class Phase3ANoOCRDocSpecificTests(SimpleTestCase):
    def test_dig_copy_detects_copied_digit_and_ignores_benign_repeated_digits(self):
        tampered = generate_tamper_dig_copy_ring()
        res_t = run_l4_doc_specific(tampered.file_bytes)
        codes_t = {e["rule_code"] for e in res_t["evidences"]}
        self.assertTrue({"DIG-COPY-01", "DIG-COPY-02"} & codes_t)
        self.assertGreaterEqual(len(res_t["links"]), 1)

        benign = generate_benign_repeated_digits()
        res_b = run_l4_doc_specific(benign.file_bytes)
        codes_b = {e["rule_code"] for e in res_b["evidences"]}
        self.assertFalse({"DIG-COPY-01", "DIG-COPY-02", "DIG-COPY-09"} & codes_b)

    def test_glyph_consistency_detects_corroborated_homoglyph(self):
        sample = generate_tamper_glyph_homoglyph_corroborated()
        res = run_l4_doc_specific(sample.file_bytes)
        self.assertIn("GLY-07", {e["rule_code"] for e in res["evidences"]})

    def test_row_pair_detects_swapped_value_against_row_label(self):
        sample = generate_tamper_row_pair_swap()
        res = run_l4_doc_specific(sample.file_bytes)
        self.assertIn("ROW-PAIR-01", {e["rule_code"] for e in res["evidences"]})
