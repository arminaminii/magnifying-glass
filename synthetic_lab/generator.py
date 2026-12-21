"""Synthetic Lab — Adversarial Document Tampering & Benign Trap Generator (100% Non-PII)."""
from dataclasses import dataclass
from typing import List
import cv2
import numpy as np


@dataclass
class SyntheticSample:
    name: str
    is_tampered: bool
    expected_rules: List[str]
    file_bytes: bytes
    filename: str
    mime_type: str
    notes: str = ""


def _draw_mock_text_row(img: np.ndarray, y: int, x_start: int, x_end: int, color=(30, 30, 30), seed: int = 1, thickness: int = 2):
    rng = np.random.default_rng(seed)
    x = x_start
    while x < x_end - 22:
        w = int(rng.integers(10, 26))
        h = int(rng.integers(10, 16))
        cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness)
        if rng.random() > 0.4:
            cv2.line(img, (x + 2, y + h // 2), (x + w - 2, y + h // 2), color, max(1, thickness - 1))
        x += w + int(rng.integers(6, 14))


def _make_base_scanned_document(h: int = 720, w: int = 560, seed: int = 10, noise_std: float = 6.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y_grad = np.linspace(236.0, 226.0, h, dtype=np.float32)[:, None, None]
    paper = np.broadcast_to(y_grad, (h, w, 3)).copy()
    paper += rng.normal(0.0, noise_std, size=(h, w, 3)).astype(np.float32)
    img = np.clip(paper, 0, 255).astype(np.uint8)

    cv2.rectangle(img, (40, 36), (w - 40, 115), (45, 48, 55), 2)
    _draw_mock_text_row(img, 58, 90, w - 90, color=(32, 34, 38), seed=seed + 1, thickness=2)
    _draw_mock_text_row(img, 84, 130, w - 130, color=(55, 58, 64), seed=seed + 2, thickness=1)
    cv2.line(img, (40, 132), (w - 40, 132), (40, 40, 40), 2)

    for idx, y in enumerate(range(170, 620, 48)):
        _draw_mock_text_row(img, y, 60, w - 60, color=(34, 36, 42), seed=seed + 10 + idx, thickness=2)
    return img


def generate_benign_clean_scan(seed: int = 101) -> SyntheticSample:
    img = _make_base_scanned_document(seed=seed, noise_std=4.5)
    img = cv2.GaussianBlur(img, (3, 3), 0.6)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok
    return SyntheticSample(
        name="benign_clean_scan",
        is_tampered=False,
        expected_rules=[],
        file_bytes=buf.tobytes(),
        filename="benign_clean_scan.jpg",
        mime_type="image/jpeg",
        notes="Normal uniformly scanned invoice with consistent noise and blur.",
    )


def generate_benign_digital_white(seed: int = 102) -> SyntheticSample:
    img = np.full((700, 540, 3), 255, dtype=np.uint8)
    cv2.line(img, (40, 120), (500, 120), (20, 20, 20), 2)
    for idx, y in enumerate(range(160, 580, 52)):
        _draw_mock_text_row(img, y, 55, 485, color=(20, 20, 20), seed=seed + idx, thickness=2)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return SyntheticSample(
        name="benign_digital_white",
        is_tampered=False,
        expected_rules=[],
        file_bytes=buf.tobytes(),
        filename="benign_digital_white.png",
        mime_type="image/png",
        notes="Clean pure-white digital export — must NOT trigger VOID-BG-01.",
    )


def generate_benign_with_med_roi(seed: int = 103) -> SyntheticSample:
    rng = np.random.default_rng(seed)
    img = np.full((960, 760, 3), 244, dtype=np.uint8)
    _draw_mock_text_row(img, 45, 70, 690, color=(30, 30, 30), seed=seed + 1, thickness=2)
    _draw_mock_text_row(img, 85, 70, 690, color=(30, 30, 30), seed=seed + 2, thickness=2)

    thumb = np.clip(65 + rng.normal(0, 28.0, size=(145, 165, 3)), 10, 180).astype(np.uint8)
    cv2.circle(thumb, (80, 72), 42, (115, 115, 115), -1)
    for r in range(2):
        for c in range(2):
            y1, x1 = 160 + r * 200, 110 + c * 240
            img[y1 : y1 + 145, x1 : x1 + 165] = thumb.copy()

    for idx, y in enumerate(range(600, 860, 50)):
        _draw_mock_text_row(img, y, 70, 690, color=(30, 30, 30), seed=seed + 20 + idx, thickness=2)

    ok, buf = cv2.imencode(".png", img)
    assert ok
    return SyntheticSample(
        name="benign_with_med_roi",
        is_tampered=False,
        expected_rules=[],
        file_bytes=buf.tobytes(),
        filename="benign_med_report.png",
        mime_type="image/png",
        notes="Medical report with 4 identical sub-frames; MED-ROI-EXCLUDE must suppress Copy-Move FP.",
    )


def generate_tamper_copy_move_bg(seed: int = 201) -> SyntheticSample:
    rng = np.random.default_rng(seed)
    img = np.clip(230 + rng.normal(0, 7.5, size=(520, 520, 3)), 0, 255).astype(np.uint8)
    img[261:345, 277:365] = img[58:142, 60:148].copy()
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return SyntheticSample(
        name="tamper_copy_move_bg",
        is_tampered=True,
        expected_rules=["CMFD-DENSE-01"],
        file_bytes=buf.tobytes(),
        filename="tamper_clone.png",
        mime_type="image/png",
        notes="Cloned textured paper patch (dx=217, dy=203).",
    )


def generate_tamper_void_bg(seed: int = 202) -> SyntheticSample:
    img = _make_base_scanned_document(seed=seed, noise_std=6.5)
    img[255:355, 80:480] = 255
    cv2.putText(img, "500,000", (180, 315), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (15, 15, 15), 2)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return SyntheticSample(
        name="tamper_void_bg_whiteout",
        is_tampered=True,
        expected_rules=["VOID-BG-01"],
        file_bytes=buf.tobytes(),
        filename="tamper_void_bg.png",
        mime_type="image/png",
        notes="Dead-white erased patch (RGB=255, var=0) surrounded by noisy off-white scanned paper.",
    )


def generate_tamper_skew_blur(seed: int = 203) -> SyntheticSample:
    h, w = 680, 620
    header_canvas = np.full((h, w, 3), 246, dtype=np.uint8)
    cv2.putText(header_canvas, "DR. F. SYNTHETIC CLINIC", (60, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (25, 25, 25), 3)
    cv2.line(header_canvas, (45, 125), (575, 125), (20, 20, 20), 4)
    M = cv2.getRotationMatrix2D((w / 2.0, 90.0), -2.5, 1.0)
    tilted_header = cv2.warpAffine(header_canvas, M, (w, h), borderValue=(246, 246, 246))
    tilted_header[:210, :] = cv2.GaussianBlur(tilted_header[:210, :], (7, 7), 2.0)

    cv2.putText(tilted_header, "Patient: Synthetic Test Case", (90, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (10, 10, 10), 2)
    cv2.putText(tilted_header, "Amount: 500/000 Toman Paid.", (90, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (10, 10, 10), 2)
    cv2.putText(tilted_header, "Date: 1405/07/28", (90, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (10, 10, 10), 2)

    ok, buf = cv2.imencode(".png", tilted_header)
    assert ok
    return SyntheticSample(
        name="tamper_skew_blur_overlay",
        is_tampered=True,
        expected_rules=["SKEW-BLUR-01"],
        file_bytes=buf.tobytes(),
        filename="tamper_skew_blur.png",
        mime_type="image/png",
        notes="Tilted (-2.5 deg) blurry letterhead + sharp 0-deg digital body text.",
    )


def generate_tamper_printer_defect(seed: int = 204) -> SyntheticSample:
    h, w = 720, 520
    img = np.full((h, w, 3), 248, dtype=np.uint8)
    row_ys = list(range(60, 660, 52))
    for idx, y in enumerate(row_ys):
        cv2.putText(img, f"ITEM {idx+1:02d} MED-CODE 14050708  896,000", (32, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2)

    for sx in [95, 185, 290, 395]:
        img[:, sx : sx + 2] = 248

    y_swap = row_ys[3]
    img[y_swap - 8 : y_swap + 28, 25 : w - 25] = 248
    cv2.putText(img, "PATIENT NAME SWAPPED 3269871031", (32, y_swap + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (15, 15, 15), 2)

    ok, buf = cv2.imencode(".png", img)
    assert ok
    return SyntheticSample(
        name="tamper_printer_defect_swap",
        is_tampered=True,
        expected_rules=["PRN-DEFECT-01"],
        file_bytes=buf.tobytes(),
        filename="tamper_printer_defect.png",
        mime_type="image/png",
        notes="Thermal receipt with 4 vertical head-burnout streaks broken on swapped row #4.",
    )


def generate_tamper_jpeg_splice(seed: int = 205, final_quality: int = 95) -> SyntheticSample:
    base = np.full((520, 520, 3), 235, dtype=np.uint8)
    for y in range(60, 460, 40):
        cv2.line(base, (40, y), (480, y), (160, 160, 160), 1)
    ok, bq60 = cv2.imencode(".jpg", base, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
    assert ok
    re_img = cv2.imdecode(bq60, cv2.IMREAD_COLOR)
    rng = np.random.default_rng(seed)
    patch = np.clip(210 + rng.normal(0, 22.0, size=(90, 140, 3)), 0, 255).astype(np.uint8)
    cv2.putText(patch, "99,000", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    re_img[183:273, 195:335] = patch
    ok, final_jpg = cv2.imencode(".jpg", re_img, [int(cv2.IMWRITE_JPEG_QUALITY), final_quality])
    assert ok
    return SyntheticSample(
        name=f"tamper_jpeg_splice_q{final_quality}",
        is_tampered=True,
        expected_rules=["ELA-ANOMALY-01", "NOISE-SPLICE-01", "JPEG-GRID-MISALIGN"],
        file_bytes=final_jpg.tobytes(),
        filename=f"tamper_splice_q{final_quality}.jpg",
        mime_type="image/jpeg",
        notes=f"Off-grid noisy splice into Q60 base, re-saved at Q{final_quality}.",
    )




def generate_benign_repeated_digits(seed: int = 104) -> SyntheticSample:
    """False-positive trap for DIG-COPY: naturally printed repeated digits ('8888') on noisy scan.

    Every '8' is rendered BEFORE adding independent camera/scanner noise, so shapes match
    but surrounding noise rings are completely independent — DIG-COPY must NOT fire!
    """
    h, w = 520, 480
    img = np.full((h, w, 3), 236, dtype=np.uint8)
    for idx, y in enumerate(range(80, 440, 62)):
        cv2.putText(img, f"88,500  88,500  1405070{idx}", (45, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (28, 28, 28), 2)
    rng = np.random.default_rng(seed)
    noisy = np.clip(img.astype(np.float32) + rng.normal(0.0, 6.0, size=img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", noisy)
    assert ok
    return SyntheticSample(
        name="benign_repeated_digits",
        is_tampered=False,
        expected_rules=[],
        file_bytes=buf.tobytes(),
        filename="benign_repeated_digits.png",
        mime_type="image/png",
        notes="Naturally repeated printed digits under independent sensor noise — must NOT trigger DIG-COPY.",
    )


def generate_tamper_dig_copy_ring(seed: int = 207) -> SyntheticSample:
    """In-document digit copy (DIG-COPY): cut a single digit '8' + 6px paper ring from row 1 and paste into row 4."""
    h, w = 520, 480
    img = np.full((h, w, 3), 236, dtype=np.uint8)
    cv2.putText(img, "12,850,000", (120, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (28, 28, 28), 2)
    cv2.putText(img, "04,350,000", (120, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (28, 28, 28), 2)
    cv2.putText(img, "06,120,000", (120, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (28, 28, 28), 2)
    cv2.putText(img, "01,490,000", (120, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (28, 28, 28), 2)

    rng = np.random.default_rng(seed)
    noisy = np.clip(img.astype(np.float32) + rng.normal(0.0, 6.5, size=img.shape), 0, 255).astype(np.uint8)

    # Locate the '8' on row 1 (around x=165..195, y=80..118) and copy-paste it + surrounding noise ring onto row 4!
    # Cut a 30x38 patch containing the '8' and its surrounding noisy paper ring, paste over the '4' on row 4
    src_patch = noisy[80:118, 168:198].copy()
    noisy[320:358, 168:198] = src_patch

    ok, buf = cv2.imencode(".png", noisy)
    assert ok
    return SyntheticSample(
        name="tamper_dig_copy_ring",
        is_tampered=True,
        expected_rules=["DIG-COPY-01", "DIG-COPY-02"],
        file_bytes=buf.tobytes(),
        filename="tamper_dig_copy.png",
        mime_type="image/png",
        notes="Single digit '8' copied with its local noise ring from row 1 onto row 4.",
    )


def generate_tamper_glyph_homoglyph_corroborated(seed: int = 208) -> SyntheticSample:
    """Homoglyph / foreign-font digit inserted into a numeric row with thicker stroke & cleaner ring (GLY-07)."""
    h, w = 440, 560
    img = np.full((h, w, 3), 235, dtype=np.uint8)
    for y in (110, 200, 290):
        cv2.putText(img, "1 2 3 4 5 6 7 8 9 0", (50, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (45, 45, 45), 2)

    rng = np.random.default_rng(seed)
    noisy = np.clip(img.astype(np.float32) + rng.normal(0.0, 6.0, size=img.shape), 0, 255).astype(np.uint8)
    noisy = cv2.GaussianBlur(noisy, (3, 3), 0.7)

    # Replace one digit on row 2 (y=200) with a razor-sharp, much thicker, darker foreign-font glyph shifted off baseline
    noisy[168:208, 222:258] = 236
    cv2.putText(noisy, "4", (226, 205), cv2.FONT_HERSHEY_DUPLEX, 1.25, (5, 5, 5), 4)

    ok, buf = cv2.imencode(".png", noisy)
    assert ok
    return SyntheticSample(
        name="tamper_glyph_homoglyph_corroborated",
        is_tampered=True,
        expected_rules=["GLY-07"],
        file_bytes=buf.tobytes(),
        filename="tamper_homoglyph.png",
        mime_type="image/png",
        notes="Foreign-font thick sharp digit inserted into uniform blurry scanned numeric row.",
    )


def generate_tamper_row_pair_swap(seed: int = 209) -> SyntheticSample:
    """Pharmacy receipt Label-vs-Value swap (ROW-PAIR-01): 5 uniform rows + 1 row with swapped sharp bold value."""
    h, w = 560, 600
    img = np.full((h, w, 3), 236, dtype=np.uint8)
    rows_text = [
        ("SERIAL", "1936139"),
        ("TRACKING", "7076607"),
        ("DATE", "14040708"),
        ("PATIENT", "ORIGINAL"),
        ("DOCTOR", "3333012"),
        ("CLINIC", "9941200"),
    ]
    ys = [90, 160, 230, 300, 370, 440]
    for (lbl, val), y in zip(rows_text, ys):
        cv2.putText(img, val, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (48, 48, 48), 2)
        cv2.putText(img, lbl, (380, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (48, 48, 48), 2)

    rng = np.random.default_rng(seed)
    noisy = np.clip(img.astype(np.float32) + rng.normal(0.0, 5.5, size=img.shape), 0, 255).astype(np.uint8)
    noisy = cv2.GaussianBlur(noisy, (3, 3), 0.9)

    # Swap ONLY the Value (left side) on row 4 (y=300) with a much bolder, taller, razor-sharp digital text on clean patch
    noisy[264:312, 48:275] = 238
    cv2.putText(noisy, "SWAPPED", (56, 302), cv2.FONT_HERSHEY_DUPLEX, 1.05, (8, 8, 8), 4)

    ok, buf = cv2.imencode(".png", noisy)
    assert ok
    return SyntheticSample(
        name="tamper_row_pair_swap",
        is_tampered=True,
        expected_rules=["ROW-PAIR-01"],
        file_bytes=buf.tobytes(),
        filename="tamper_row_pair.png",
        mime_type="image/png",
        notes="Value side of row #4 digitally replaced with different stroke/height/sharpness vs its own row label.",
    )




def generate_benign_bw_physical_stamp(seed: int = 105) -> SyntheticSample:
    h, w = 640, 560
    img = np.full((h, w, 3), 236, dtype=np.uint8)
    for y in (120, 210, 300, 440, 520):
        cv2.line(img, (40, y), (520, y), (42, 42, 42), 2)
    for idx, y in enumerate((95, 185, 275)):
        cv2.putText(img, f"FIELD {idx+1}  RECORD-1404  54,740,080", (55, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (38, 38, 38), 2)

    cv2.circle(img, (340, 440), 58, (55, 55, 55), 3)
    cv2.circle(img, (340, 440), 46, (65, 65, 65), 2)
    cv2.putText(img, "CLINIC", (305, 434), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (55, 55, 55), 2)
    cv2.putText(img, "SEAL", (315, 456), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (55, 55, 55), 2)

    rng = np.random.default_rng(seed)
    noisy = np.clip(img.astype(np.float32) + rng.normal(0.0, 5.5, size=img.shape), 0, 255).astype(np.uint8)
    noisy = cv2.GaussianBlur(noisy, (3, 3), 0.6)

    ok, buf = cv2.imencode(".png", noisy)
    assert ok
    return SyntheticSample(
        name="benign_bw_physical_stamp",
        is_tampered=False,
        expected_rules=[],
        file_bytes=buf.tobytes(),
        filename="benign_bw_stamp.png",
        mime_type="image/png",
        notes="Genuine B&W physical stamp overlapping table line on noisy scan — must NOT trigger SIGN/STAMP.",
    )


def generate_tamper_dotline_erased(seed: int = 210) -> SyntheticSample:
    h, w = 520, 620
    img = np.full((h, w, 3), 235, dtype=np.uint8)
    for y_dot in (150, 260, 370):
        for x in range(60, 560, 14):
            cv2.circle(img, (x, y_dot), 2, (35, 35, 35), -1)

    rng = np.random.default_rng(seed)
    noisy = np.clip(img.astype(np.float32) + rng.normal(0.0, 5.0, size=img.shape), 0, 255).astype(np.uint8)
    noisy[248:272, 218:325] = 247
    cv2.putText(noisy, "1405/2/14", (215, 254), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (22, 22, 60), 2)

    ok, buf = cv2.imencode(".png", noisy)
    assert ok
    return SyntheticSample(
        name="tamper_dotline_erased",
        is_tampered=True,
        expected_rules=["DOTLINE-01"],
        file_bytes=buf.tobytes(),
        filename="tamper_dotline.png",
        mime_type="image/png",
        notes="Printed dotted line erased under modified date on row 2.",
    )


def generate_tamper_hand_ink_two_pens(seed: int = 211) -> SyntheticSample:
    h, w = 440, 580
    img = np.full((h, w, 3), 238, dtype=np.uint8)
    blue_pen = (175, 75, 25)
    second_pen = (30, 28, 125)
    cv2.putText(img, "1 4 0 5 / 0 2 / 1 4", (60, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.9, blue_pen, 3)

    digits = ["6", "5", "0", ",", "0", "0", "0", "0"]
    x = 70
    for idx, ch in enumerate(digits):
        col = second_pen if idx in (0, 1) else blue_pen
        cv2.putText(img, ch, (x, 285), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 3)
        x += 48

    rng = np.random.default_rng(seed)
    noisy = np.clip(img.astype(np.float32) + rng.normal(0.0, 4.0, size=img.shape), 0, 255).astype(np.uint8)

    ok, buf = cv2.imencode(".png", noisy)
    assert ok
    return SyntheticSample(
        name="tamper_hand_ink_two_pens",
        is_tampered=True,
        expected_rules=["HAND-INK-01"],
        file_bytes=buf.tobytes(),
        filename="tamper_hand_ink.png",
        mime_type="image/png",
        notes="Blue-pen numeric field with 2 digits overwritten using a second pen (CIE Lab divergence).",
    )


def generate_tamper_sign_cutout_halo(seed: int = 212) -> SyntheticSample:
    h, w = 640, 560
    img = np.full((h, w, 3), 230, dtype=np.uint8)
    for y in (120, 210, 300, 450, 530):
        cv2.line(img, (40, y), (520, y), (45, 45, 45), 2)
    for idx, y in enumerate((95, 185, 275)):
        cv2.putText(img, f"ROW {idx+1}  INVOICE-1405  12,500,000", (55, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (42, 42, 42), 2)

    rng = np.random.default_rng(seed)
    noisy = np.clip(img.astype(np.float32) + rng.normal(0.0, 6.5, size=img.shape), 0, 255).astype(np.uint8)
    noisy = cv2.GaussianBlur(noisy, (3, 3), 0.9)

    noisy[400:505, 280:460] = 252
    pts = np.array([[295, 475], [325, 425], [355, 485], [390, 415], [420, 468], [445, 430]], dtype=np.int32)
    cv2.polylines(noisy, [pts], False, (12, 12, 12), 3, lineType=cv2.LINE_AA)
    cv2.ellipse(noisy, (370, 455), (58, 22), -12, 0, 360, (12, 12, 12), 2, lineType=cv2.LINE_AA)

    ok, buf = cv2.imencode(".png", noisy)
    assert ok
    return SyntheticSample(
        name="tamper_sign_cutout_halo",
        is_tampered=True,
        expected_rules=["SIGN-01", "SIGN-03", "SIGN-10"],
        file_bytes=buf.tobytes(),
        filename="tamper_sign_cutout.png",
        mime_type="image/png",
        notes="Monochrome black signature pasted with clean cutout box severing underlying table line.",
    )




def generate_tamper_ai_glyph_melt(seed: int = 213) -> SyntheticSample:
    """AI-edited / diffusion-upscaled letterhead text with wavy melted strokes & muddy diffusion halo (AI-GLYPH-01)."""
    h, w = 560, 620
    img = np.full((h, w, 3), 238, dtype=np.uint8)

    # Render 5 clean uniform body rows
    ys = [190, 260, 330, 400, 470]
    for idx, y in enumerate(ys):
        cv2.putText(img, f"MICROSCOPIC SECTION {idx+1}: MUCINOUS GLANDS NORMAL", (45, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (30, 30, 30), 2)

    # Render top header row (y=95) and simulate AI diffusion/upscale warping + thick muddy mid-tone halo
    hdr = np.full((110, w, 3), 238, dtype=np.uint8)
    cv2.putText(hdr, "PATHOLOGY LAB DR. SYNTHETIC HEADER", (45, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (22, 22, 22), 2)
    # Apply elastic sinusoidal warping (simulating AI melted/garbled connected strokes)
    map_y, map_x = np.indices((110, w), dtype=np.float32)
    map_x += 3.2 * np.sin(map_y / 3.5) + 1.8 * np.cos(map_x / 5.5)
    map_y += 2.6 * np.cos(map_x / 4.2)
    warped = cv2.remap(hdr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=(238, 238, 238))
    # Add characteristic diffusion soft gray ringing/halo around melted strokes
    halo = cv2.GaussianBlur(warped, (11, 11), 3.2)
    melted = cv2.addWeighted(warped, 0.55, halo, 0.45, 0)
    img[20:130, :] = melted

    rng = np.random.default_rng(seed)
    noisy = np.clip(img.astype(np.float32) + rng.normal(0.0, 3.0, size=img.shape), 0, 255).astype(np.uint8)

    ok, buf = cv2.imencode(".png", noisy)
    assert ok
    return SyntheticSample(
        name="tamper_ai_glyph_melt",
        is_tampered=True,
        expected_rules=["AI-GLYPH-01"],
        file_bytes=buf.tobytes(),
        filename="tamper_ai_glyph_melt.png",
        mime_type="image/png",
        notes="AI-warped/melted letterhead strokes with diffusion mid-tone halo above clean body rows.",
    )




def generate_tamper_rotated_copy_move(seed: int = 214) -> SyntheticSample:
    """Rotation-invariant Copy-Move (CMFD-ROT-01): textured logo/stamp patch rotated 28 degrees and pasted elsewhere."""
    rng = np.random.default_rng(seed)
    h, w = 540, 540
    img = np.clip(234 + rng.normal(0.0, 5.5, size=(h, w, 3)), 0, 255).astype(np.uint8)

    # Create a distinctive textured graphic patch (e.g. patterned seal/emblem) at (50..170, 50..170)
    patch = np.clip(228 + rng.normal(0.0, 12.0, size=(120, 120, 3)), 0, 255).astype(np.uint8)
    cv2.circle(patch, (60, 60), 46, (50, 75, 165), 3)
    cv2.circle(patch, (60, 60), 30, (50, 75, 165), 2)
    cv2.line(patch, (22, 60), (98, 60), (45, 65, 145), 2)
    cv2.putText(patch, "LAB-7", (26, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 55, 140), 2)
    cv2.putText(patch, "1405", (34, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (40, 55, 140), 2)

    img[50:170, 50:170] = patch

    # Rotate patch by 28 degrees and paste at (310..430, 310..430)
    M = cv2.getRotationMatrix2D((60.0, 60.0), 28.0, 1.0)
    rot_patch = cv2.warpAffine(patch, M, (120, 120), flags=cv2.INTER_LINEAR, borderValue=(234, 234, 234))
    mask = cv2.warpAffine(np.full((120, 120), 255, dtype=np.uint8), M, (120, 120), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    roi = img[310:430, 310:430]
    roi[mask] = rot_patch[mask]
    img[310:430, 310:430] = roi

    ok, buf = cv2.imencode(".png", img)
    assert ok
    return SyntheticSample(
        name="tamper_rotated_copy_move",
        is_tampered=True,
        expected_rules=["CMFD-ROT-01"],
        file_bytes=buf.tobytes(),
        filename="tamper_rot_cmfd.png",
        mime_type="image/png",
        notes="Textured seal patch cloned and rotated by 28 degrees onto another corner.",
    )


def generate_tamper_same_thickness_homoglyph(seed: int = 215) -> SyntheticSample:
    """Same-thickness / same-height alien-shape homoglyph inside a repeating numeric row + slight baseline shift (GLY-02/GLY-07)."""
    h, w = 360, 560
    img = np.full((h, w, 3), 236, dtype=np.uint8)

    # Row of 8 identical-thickness, identical-height '0' digits (all have Euler=0, oval loop),
    # EXCEPT index 4 which is an alien-topology '7' (Euler=1, sharp corner) with exact same stroke thickness & height
    # and a subtle 5px baseline shift + slightly sharper edge!
    xs = [60 + i * 52 for i in range(8)]
    for idx, x in enumerate(xs):
        if idx == 4:
            continue
        cv2.putText(img, "0", (x, 195), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (42, 42, 42), 2)

    rng = np.random.default_rng(seed)
    noisy = np.clip(img.astype(np.float32) + rng.normal(0.0, 5.5, size=img.shape), 0, 255).astype(np.uint8)
    noisy = cv2.GaussianBlur(noisy, (3, 3), 0.7)

    # Insert alien-shape same-thickness digit '7' with subtle baseline jump & clean ring
    cv2.putText(noisy, "7", (xs[4], 188), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 25, 25), 2)

    ok, buf = cv2.imencode(".png", noisy)
    assert ok
    return SyntheticSample(
        name="tamper_same_thickness_homoglyph",
        is_tampered=True,
        expected_rules=["GLY-02", "GLY-07"],
        file_bytes=buf.tobytes(),
        filename="tamper_same_thick_homoglyph.png",
        mime_type="image/png",
        notes="Same-thickness, same-height alien-shape digit inserted into uniform numeric row (shape clustering).",
    )




def generate_tamper_abc_combined_forgery(seed: int = 216) -> SyntheticSample:
    """True 3-region A + B -> C forgery:
    - Region A (donor background): textured paper patch cloned onto target field C
    - Region B (donor digit): digit '8' copied from row 1 with its noise ring onto target field C
    - Target C: sits on an erased dotted line, triggering A->C + B->C + DOTLINE-01 convergence!
    """
    h, w = 560, 520
    rng = np.random.default_rng(seed)
    img = np.clip(232 + rng.normal(0.0, 6.5, size=(h, w, 3)), 0, 255).astype(np.uint8)

    cv2.putText(img, "12,850,000", (120, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (28, 28, 28), 2)
    cv2.putText(img, "04,350,000", (120, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (28, 28, 28), 2)
    for x in range(55, 470, 14):
        cv2.circle(img, (x, 310), 2, (36, 36, 36), -1)

    noisy = np.clip(img.astype(np.float32) + rng.normal(0.0, 5.5, size=img.shape), 0, 255).astype(np.uint8)

    # Step 1 (A -> C): Clone 96x156 textured blank paper patch onto target field C
    patch_a = noisy[420:516, 40:196].copy()
    noisy[252:348, 150:306] = patch_a

    # Step 2 (B -> C): Copy digit '8' + 5px noise ring from row 1 onto target field C
    digit_b = noisy[80:118, 168:198].copy()
    noisy[274:312, 262:292] = digit_b

    ok, buf = cv2.imencode(".png", noisy)
    assert ok
    return SyntheticSample(
        name="tamper_abc_combined_forgery",
        is_tampered=True,
        expected_rules=["CMFD-DENSE-01", "DIG-COPY-01", "DIG-COPY-02", "DOTLINE-01"],
        file_bytes=buf.tobytes(),
        filename="tamper_abc_combined.png",
        mime_type="image/png",
        notes="Combined A (cloned paper) + B (copied digit) -> C (target field on erased dotted line).",
    )


def generate_low_conf_severely_degraded(seed: int = 305) -> SyntheticSample:
    h, w = 210, 210
    canvas = np.full((h, w, 3), 236, dtype=np.uint8)
    canvas[:, 182:] = 175
    canvas[182:, :] = 175
    cv2.putText(canvas, "REC 1405", (22, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (55, 55, 55), 1)
    cv2.putText(canvas, "AMT 5000", (22, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (55, 55, 55), 1)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.9)
    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 45])
    assert ok
    return SyntheticSample(
        name="low_conf_severely_degraded",
        is_tampered=False,
        expected_rules=[],
        file_bytes=buf.tobytes(),
        filename="low_conf_degraded.jpg",
        mime_type="image/jpeg",
        notes="Tiny 210x210 Q45 bezel screenshot — must route to review_low_confidence.",
    )


def build_regression_suite() -> List[SyntheticSample]:
    return [
        generate_benign_clean_scan(),
        generate_benign_digital_white(),
        generate_benign_with_med_roi(),
        generate_benign_repeated_digits(),
        generate_benign_bw_physical_stamp(),
        generate_tamper_copy_move_bg(),
        generate_tamper_void_bg(),
        generate_tamper_skew_blur(),
        generate_tamper_printer_defect(),
        generate_tamper_jpeg_splice(final_quality=95),
        generate_tamper_jpeg_splice(seed=206, final_quality=80),
        generate_tamper_dig_copy_ring(),
        generate_tamper_glyph_homoglyph_corroborated(),
        generate_tamper_row_pair_swap(),
        generate_tamper_dotline_erased(),
        generate_tamper_hand_ink_two_pens(),
        generate_tamper_sign_cutout_halo(),
        generate_tamper_ai_glyph_melt(),
        generate_tamper_rotated_copy_move(),
        generate_tamper_same_thickness_homoglyph(),
        generate_tamper_abc_combined_forgery(),
    ]
