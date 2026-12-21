import cv2
import numpy as np
from django.test import SimpleTestCase
from pipeline.l2_classical import run_l2_classical
from pipeline.l2_classical.cfa_resampling import _compute_benford_dct_divergence, run_cfa_resampling_benford
from pipeline.l4_5_crossdoc.duplicate_crop import (
    bow_cosine_similarity,
    deserialize_signature_npz,
    extract_page_visual_signature,
    match_subimage_homography,
    serialize_signature_npz,
)
from pipeline.l4_doc_specific import run_l4_doc_specific
from synthetic_lab.crossdoc_suite import _make_detailed_receipt
from synthetic_lab.generator import (
    generate_tamper_rotated_copy_move,
    generate_tamper_same_thickness_homoglyph,
)


class Phase0To4BCompletionTests(SimpleTestCase):
    def test_rotated_copy_move_detected(self):
        sample = generate_tamper_rotated_copy_move()
        res = run_l2_classical(sample.file_bytes, is_jpeg=False)
        self.assertIn("CMFD-ROT-01", {e["rule_code"] for e in res["evidences"]})

    def test_same_thickness_homoglyph_shape_clustering(self):
        sample = generate_tamper_same_thickness_homoglyph()
        res = run_l4_doc_specific(sample.file_bytes)
        codes = {e["rule_code"] for e in res["evidences"]}
        self.assertTrue({"GLY-02", "GLY-07"} & codes, f"Got {codes}")

    def test_benford_dct_and_cfa_resampling_execute_cleanly(self):
        rng = np.random.default_rng(11)
        img = np.clip(180 + rng.normal(0, 20, size=(320, 320, 3)), 0, 255).astype(np.uint8)
        ok, jbuf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        self.assertTrue(ok)
        dec = cv2.imdecode(jbuf, cv2.IMREAD_COLOR)
        ben = _compute_benford_dct_divergence(cv2.cvtColor(dec, cv2.COLOR_BGR2GRAY))
        self.assertEqual(ben["valid"], 1.0)
        res = run_cfa_resampling_benford(dec, is_jpeg=True)
        self.assertIn("benford_dct", res["meta"])

    def test_sift_npz_cache_roundtrip_and_crop_matching(self):
        full = _make_detailed_receipt(seed=301)
        crop = full[90:620, 20:540].copy()
        sig_full = extract_page_visual_signature(full)
        npz_bytes = serialize_signature_npz(sig_full)
        restored = deserialize_signature_npz(npz_bytes, phash=sig_full["phash"], bow_vec=sig_full["bow_vec"])
        self.assertGreater(bow_cosine_similarity(sig_full["bow_vec"], restored["bow_vec"]), 0.999)

        sig_crop = extract_page_visual_signature(crop)
        m = match_subimage_homography(sig_crop, restored)
        self.assertTrue(m["matched"], m)
