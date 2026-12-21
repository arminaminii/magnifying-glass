import io
import cv2
import numpy as np
from django.test import SimpleTestCase
from PIL import Image
from pipeline.l0_audit import run_l0_audit
from pipeline.l0_audit.hashing import hamming_distance
from pipeline.l1_docsplit import run_l1_docsplit


class Phase1UnitTests(SimpleTestCase):
    def test_magic_spoof_and_phash(self):
        buf = io.BytesIO()
        Image.new("RGB", (240, 320), (240, 242, 245)).save(buf, format="PNG")
        res = run_l0_audit(buf.getvalue(), "fake.jpg", declared_mime="image/jpeg")
        self.assertTrue(res["extension_spoofed"])
        self.assertEqual(res["detected_mime"], "image/png")
        self.assertEqual(hamming_distance(res["phash"], res["phash"]), 0)

    def test_xmp_and_dqt(self):
        buf = io.BytesIO()
        Image.new("RGB", (300, 300), (250, 250, 250)).save(buf, format="JPEG", quality=85)
        raw = buf.getvalue()
        xmp = b"<x:xmpmeta><xmp:CreatorTool>Adobe Photoshop 2025</xmp:CreatorTool><photoshop:DocumentAncestors/></x:xmpmeta>"
        res = run_l0_audit(raw[:-2] + xmp + raw[-2:], "edited.jpg", declared_mime="image/jpeg")
        codes = {a["code"] for a in res["triage_alerts"]}
        self.assertIn("EXIF-EDITOR-DETECTED", codes)
        self.assertIn("XMP-ANCESTORS", codes)

    def test_docsplit_and_raw_preservation(self):
        single = np.full((500, 400, 3), 245, dtype=np.uint8)
        ok, sbuf = cv2.imencode(".jpg", single)
        self.assertTrue(ok)
        raw_bytes = sbuf.tobytes()
        splits_single = run_l1_docsplit(raw_bytes, "image/jpeg", generate_dewarp_preview=False)
        self.assertEqual(len(splits_single), 1)
        self.assertEqual(splits_single[0]["raw_bytes"], raw_bytes)

        desk = np.full((800, 1200, 3), 55, dtype=np.uint8)
        desk[100:700, 80:520] = 242
        desk[120:680, 660:1110] = 245
        ok, mbuf = cv2.imencode(".png", desk)
        self.assertTrue(ok)
        splits_multi = run_l1_docsplit(mbuf.tobytes(), "image/png", generate_dewarp_preview=False)
        self.assertEqual(len(splits_multi), 2)
