"""Synthetic Lab — Phase 4B Cross-Document & Registry Regression Suite (100% Non-PII).

Tests 4 critical cross-document scenarios:
1. `tamper_cropped_resubmission` (TP -> CROSS-CROP-01): Cropped JPG of an archived full receipt
2. `tamper_digital_stamp_sticker` (TP -> CROSS-STAMP-CLONE-01): 100% identical digital stamp pasted on 2 pages
3. `benign_physical_stamp_reuse` (TN -> NO FP): Same doctor's real physical stamp pressed twice with natural ink/pressure/noise variation
4. `tamper_signature_mismatch` (TP -> CROSS-SIGN-MISMATCH-01): Two structurally incompatible signatures under the same doctor entity
"""
from typing import Any, Dict, List
import cv2
import numpy as np
from pipeline.l4_5_crossdoc import run_l4_5_crossdoc
from pipeline.l4_5_crossdoc.duplicate_crop import extract_page_visual_signature
from pipeline.l4_5_crossdoc.stamp_registry import extract_stamp_signature_crops


def _encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _make_detailed_receipt(seed: int = 301) -> np.ndarray:
    h, w = 820, 560
    img = np.full((h, w, 3), 238, dtype=np.uint8)
    cv2.rectangle(img, (25, 25), (w - 25, h - 25), (60, 60, 60), 2)
    cv2.putText(img, "SYNTHETIC PHARMACY RECEIPT #1936139", (45, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (25, 25, 25), 2)
    for i, y in enumerate(range(130, 740, 55)):
        cv2.line(img, (35, y + 18), (w - 35, y + 18), (140, 140, 140), 1)
        cv2.putText(img, f"DRUG-{i+1:02d} OMEPRAZOLE 20MG  QTY:{(i+1)*10}  {(i+1)*224},000", (45, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 30), 1)
    rng = np.random.default_rng(seed)
    return np.clip(img.astype(np.float32) + rng.normal(0.0, 4.0, size=img.shape), 0, 255).astype(np.uint8)


def _draw_stamp_patch(seed: int = 1, pressure_jitter: bool = False) -> np.ndarray:
    """Create a 140x140 blue circular clinic stamp patch on paper background."""
    patch = np.full((140, 140, 3), 236, dtype=np.uint8)
    blue = (175, 72, 28)
    cv2.circle(patch, (70, 70), 56, blue, 3)
    cv2.circle(patch, (70, 70), 44, blue, 2)
    cv2.putText(patch, "MEHRAN", (36, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.52, blue, 2)
    cv2.putText(patch, "57000", (42, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.50, blue, 2)
    rng = np.random.default_rng(seed)
    if pressure_jitter:
        # Realistic physical stamp impression: uneven ink density + micro ink dropouts + independent grain
        drop = rng.random((140, 140)) < 0.22
        patch[drop] = 232
        grad = np.linspace(0.75, 1.25, 140, dtype=np.float32)[None, :, None]
        patch = np.clip(236.0 - (236.0 - patch.astype(np.float32)) * grad, 0, 255).astype(np.uint8)
    patch = np.clip(patch.astype(np.float32) + rng.normal(0.0, 5.0, size=patch.shape), 0, 255).astype(np.uint8)
    return patch


def run_crossdoc_regression_suite() -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    tp = fp = tn = fn = 0

    # --- Scenario 1: Cropped Resubmission (TP -> CROSS-CROP-01) ---
    full_receipt = _make_detailed_receipt(seed=301)
    cropped_receipt = full_receipt[90:620, 20:540].copy()  # cropped middle section
    ref_sig = extract_page_visual_signature(full_receipt)
    ref_sig["page_id"] = "ARCHIVE-RECEIPT-001"
    ref_sig["label"] = "CASE-001/full_receipt.pdf"

    res1 = run_l4_5_crossdoc(_encode_png(cropped_receipt), peer_signatures=[ref_sig])
    rules1 = sorted({e["rule_code"] for e in res1["evidences"]})
    hit1 = "CROSS-CROP-01" in rules1
    pred1 = res1["score"] >= 40.0
    tp += 1 if pred1 else 0
    fn += 0 if pred1 else 1
    records.append({"name": "tamper_cropped_resubmission", "outcome": "TP" if pred1 else "FN", "score": res1["score"], "rules": rules1, "expected_rule_hit": hit1})

    # --- Scenario 2: Digital Sticker Stamp Reused Identically Across 2 Pages (TP -> CROSS-STAMP-CLONE-01) ---
    sticker = _draw_stamp_patch(seed=50, pressure_jitter=False)
    page_a = np.full((600, 520, 3), 236, dtype=np.uint8)
    page_b = np.full((600, 520, 3), 236, dtype=np.uint8)
    cv2.putText(page_a, "PAGE 1 REPORT CONTENT", (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2)
    cv2.putText(page_b, "PAGE 3 DIFFERENT REPORT", (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2)
    page_a[360:500, 300:440] = sticker.copy()
    page_b[340:480, 120:260] = sticker.copy()  # Exact digital sticker copy!

    reg_a = extract_stamp_signature_crops(page_a, entity_label="Dr. Mehran")
    for idx, r in enumerate(reg_a):
        r["id"] = f"REG-A-{idx}"
    res2 = run_l4_5_crossdoc(_encode_png(page_b), registry_entries=reg_a, entity_label="Dr. Mehran")
    rules2 = sorted({e["rule_code"] for e in res2["evidences"]})
    hit2 = "CROSS-STAMP-CLONE-01" in rules2
    pred2 = res2["score"] >= 40.0
    tp += 1 if pred2 else 0
    fn += 0 if pred2 else 1
    records.append({"name": "tamper_digital_stamp_sticker", "outcome": "TP" if pred2 else "FN", "score": res2["score"], "rules": rules2, "expected_rule_hit": hit2})

    # --- Scenario 3: Genuine Physical Stamp Pressed Twice (TN -> Must NOT fire CROSS-STAMP-CLONE-01) ---
    phys1 = _draw_stamp_patch(seed=61, pressure_jitter=True)
    phys2 = _draw_stamp_patch(seed=92, pressure_jitter=True)
    # Slight natural 12-degree hand rotation on second impression
    M = cv2.getRotationMatrix2D((70.0, 70.0), 12.0, 1.0)
    phys2 = cv2.warpAffine(phys2, M, (140, 140), borderValue=(236, 236, 236))

    p_clean1 = np.full((600, 520, 3), 236, dtype=np.uint8)
    p_clean2 = np.full((600, 520, 3), 236, dtype=np.uint8)
    cv2.putText(p_clean1, "PHYSICAL STAMP PAGE 1", (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2)
    cv2.putText(p_clean2, "PHYSICAL STAMP PAGE 2", (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2)
    p_clean1[360:500, 300:440] = phys1
    p_clean2[350:490, 280:420] = phys2

    reg_p1 = extract_stamp_signature_crops(p_clean1, entity_label="Dr. Mehran")
    for idx, r in enumerate(reg_p1):
        r["id"] = f"REG-P1-{idx}"
    res3 = run_l4_5_crossdoc(_encode_png(p_clean2), registry_entries=reg_p1, entity_label="Dr. Mehran")
    rules3 = sorted({e["rule_code"] for e in res3["evidences"]})
    pred3 = res3["score"] >= 40.0
    fp += 1 if pred3 else 0
    tn += 0 if pred3 else 1
    records.append({"name": "benign_physical_stamp_reuse", "outcome": "FP" if pred3 else "TN", "score": res3["score"], "rules": rules3, "expected_rule_hit": (not pred3)})

    # --- Scenario 4: Signature Contradiction Under Same Doctor Entity (TP -> CROSS-SIGN-MISMATCH-01) ---
    doc_s1 = np.full((560, 520, 3), 240, dtype=np.uint8)
    doc_s2 = np.full((560, 520, 3), 240, dtype=np.uint8)
    # Doctor's genuine wide horizontal flourish signature on doc 1
    pts1 = np.array([[100, 420], [180, 360], [260, 425], [340, 370], [420, 415]], dtype=np.int32)
    cv2.polylines(doc_s1, [pts1], False, (25, 25, 25), 3)
    cv2.line(doc_s1, (100, 435), (420, 430), (25, 25, 25), 2)

    # Completely different tall compact vertical loop signature attributed to same doctor on doc 2
    pts2 = np.array([[220, 310], [275, 345], [215, 395], [280, 445], [225, 480]], dtype=np.int32)
    cv2.polylines(doc_s2, [pts2], False, (25, 25, 25), 4)
    cv2.line(doc_s2, (250, 305), (250, 485), (25, 25, 25), 3)

    reg_s1 = extract_stamp_signature_crops(doc_s1, entity_label="Dr. Hoda Haghnazar")
    for idx, r in enumerate(reg_s1):
        r["id"] = f"REG-S1-{idx}"
        r["kind"] = "signature"
    res4 = run_l4_5_crossdoc(_encode_png(doc_s2), registry_entries=reg_s1, entity_label="Dr. Hoda Haghnazar")
    rules4 = sorted({e["rule_code"] for e in res4["evidences"]})
    hit4 = "CROSS-SIGN-MISMATCH-01" in rules4
    pred4 = res4["score"] >= 40.0
    tp += 1 if pred4 else 0
    fn += 0 if pred4 else 1
    records.append({"name": "tamper_signature_mismatch", "outcome": "TP" if pred4 else "FN", "score": res4["score"], "rules": rules4, "expected_rule_hit": hit4})

    precision = round(tp / max(1, tp + fp), 4)
    recall = round(tp / max(1, tp + fn), 4)
    f1 = round(2 * precision * recall / max(1e-6, precision + recall), 4)
    fpr = round(fp / max(1, fp + tn), 4)
    return {
        "metrics": {"total": len(records), "tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": precision, "recall": recall, "f1": f1, "false_positive_rate": fpr},
        "records": records,
    }
