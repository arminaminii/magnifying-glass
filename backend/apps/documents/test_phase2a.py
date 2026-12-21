import cv2
import numpy as np
from django.test import SimpleTestCase
from pipeline.l2_classical import run_l2_classical


class Phase2AClassicalForensicsTests(SimpleTestCase):
    def test_dense_copy_move_detects_cloned_textured_patch_and_respects_med_roi(self):
        rng = np.random.default_rng(123)
        img = np.clip(230 + rng.normal(0, 7.0, size=(500, 500, 3)), 0, 255).astype(np.uint8)
        # Clone an 80x80 textured paper region from (60,60) to (280,260)
        img[260:340, 280:360] = img[60:140, 60:140].copy()
        ok, buf = cv2.imencode(".png", img)
        self.assertTrue(ok)

        res = run_l2_classical(buf.tobytes(), med_roi_masks=[], is_jpeg=False)
        codes = {e["rule_code"] for e in res["evidences"]}
        self.assertIn("CMFD-DENSE-01", codes)
        self.assertGreaterEqual(len(res["links"]), 1)
        self.assertIn("copy_move", res["layer_pngs"])

        # Now mask out the target region via MED-ROI-EXCLUDE -> clone must NOT trigger
        res_excl = run_l2_classical(buf.tobytes(), med_roi_masks=[[250, 250, 380, 360]], is_jpeg=False)
        codes_excl = {e["rule_code"] for e in res_excl["evidences"]}
        self.assertNotIn("CMFD-DENSE-01", codes_excl)

    def test_noise_too_clean_detects_denoised_patch_on_noisy_scan(self):
        rng = np.random.default_rng(99)
        scan = np.clip(225 + rng.normal(0, 8.5, size=(480, 480, 3)), 0, 255).astype(np.uint8)
        # Paste a dead-clean whiteout patch
        scan[160:250, 140:300] = 250
        ok, buf = cv2.imencode(".png", scan)
        self.assertTrue(ok)

        res = run_l2_classical(buf.tobytes(), med_roi_masks=[], is_jpeg=False)
        codes = {e["rule_code"] for e in res["evidences"]}
        self.assertIn("NOISE-TOO-CLEAN-01", codes)
        self.assertTrue(len(res["layer_pngs"]["noise_residual"]) > 100)
        self.assertTrue(len(res["layer_pngs"]["noise_variance"]) > 100)
