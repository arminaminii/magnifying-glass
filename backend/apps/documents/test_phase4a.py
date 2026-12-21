import cv2
import numpy as np
from django.test import SimpleTestCase
from pipeline.l3_deep import run_l3_deep
from pipeline.l3_deep.backends import BaseInferenceBackend
from pipeline.l3_deep.registry import check_license_eligibility
from synthetic_lab.generator import generate_benign_clean_scan, generate_tamper_ai_glyph_melt


class _MockTritonBackend(BaseInferenceBackend):
    backend_name = "mock_triton"

    def is_model_ready(self, model_name: str) -> bool:
        return model_name in {"trufor", "catnet", "safire", "doctamper_adcd", "universal_fake_detect"}

    def infer(self, model_name: str, inputs):
        if model_name == "trufor":
            m = np.zeros((1, 1, 512, 512), dtype=np.float32)
            m[0, 0, 140:260, 160:320] = 0.92
            c = np.full((1, 1, 512, 512), 0.88, dtype=np.float32)
            return {"manipulation_map": m, "confidence_map": c}
        if model_name in {"catnet", "safire", "doctamper_adcd"}:
            m = np.zeros((1, 1, 512, 512), dtype=np.float32)
            m[0, 0, 140:260, 160:320] = 0.86
            return {"manipulation_map": m}
        if model_name == "universal_fake_detect":
            return {"fake_logit": np.array([[0.12]], dtype=np.float32)}
        return None


class Phase4ADeepLayerTests(SimpleTestCase):
    def test_catnet_commercial_license_gate(self):
        ok_default, reason = check_license_eligibility("catnet", allow_noncommercial=False, internally_retrained_models=[])
        self.assertFalse(ok_default)
        self.assertIn("blocked_noncommercial", reason)

        ok_retrained, _ = check_license_eligibility("catnet", allow_noncommercial=False, internally_retrained_models=["catnet"])
        self.assertTrue(ok_retrained)

    def test_mock_triton_wrappers_and_med_roi_exclusion(self):
        img = np.full((512, 512, 3), 240, dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        self.assertTrue(ok)

        res = run_l3_deep(
            buf.tobytes(),
            is_jpeg=True,
            allow_noncommercial=False,
            internally_retrained_models=[],
            trigger_safire=True,
            backend_override=_MockTritonBackend(),
        )
        codes = {e["rule_code"] for e in res["evidences"]}
        self.assertIn("TRUFOR-MASK-01", codes)
        self.assertIn("SAFIRE-MULTISOURCE-01", codes)
        self.assertIn("DOCTAMPER-TEXT-01", codes)
        # CAT-Net must be blocked by commercial license gate!
        self.assertNotIn("CATNET-DCT-01", codes)
        self.assertIn("blocked_noncommercial", res["meta"]["model_statuses"]["catnet"])
        self.assertTrue(res["deep_mask_png"].startswith(b"\x89PNG"))

        # Verify MED-ROI-EXCLUDE masks out DL hotspot cleanly
        res_excl = run_l3_deep(
            buf.tobytes(),
            is_jpeg=True,
            med_roi_masks=[[120, 120, 340, 280]],
            backend_override=_MockTritonBackend(),
        )
        self.assertNotIn("TRUFOR-MASK-01", {e["rule_code"] for e in res_excl["evidences"]})

    def test_ai_glyph_detects_melted_header_and_ignores_benign_scan(self):
        tampered = generate_tamper_ai_glyph_melt()
        res_t = run_l3_deep(tampered.file_bytes, is_jpeg=False, backend_mode="local_stub")
        self.assertIn("AI-GLYPH-01", {e["rule_code"] for e in res_t["evidences"]})

        benign = generate_benign_clean_scan()
        res_b = run_l3_deep(benign.file_bytes, is_jpeg=True, backend_mode="local_stub")
        self.assertNotIn("AI-GLYPH-01", {e["rule_code"] for e in res_b["evidences"]})
