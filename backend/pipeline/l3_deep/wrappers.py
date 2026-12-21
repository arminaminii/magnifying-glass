"""Layer 3.3 — Model Wrappers for TruFor, CAT-Net, SAFIRE, DocTamper/ADCD-Net & UniversalFakeDetect."""
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from pipeline.l2_classical.heatmap_utils import apply_med_roi_exclusion, extract_hotspot_boxes
from .backends import BaseInferenceBackend
from .registry import MODEL_REGISTRY, check_license_eligibility

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _preprocess_rgb_nchw(image_bgr: np.ndarray, size_hw: Tuple[int, int]) -> np.ndarray:
    h, w = size_hw
    rgb = cv2.cvtColor(cv2.resize(image_bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _extract_prob_map(arr: np.ndarray, out_hw: Tuple[int, int]) -> np.ndarray:
    """Normalize arbitrary (1, C, H, W) or (H, W) logits/probabilities into a [0, 1] 2D map."""
    a = np.squeeze(arr).astype(np.float32)
    if a.ndim == 3:
        # Take foreground/tamper channel (index 1 if 2-class, else max across channels)
        a = a[1] if a.shape[0] == 2 else np.max(a, axis=0)
    if float(np.min(a)) < 0.0 or float(np.max(a)) > 1.0:
        a = _sigmoid(a)
    if a.shape[:2] != out_hw:
        a = cv2.resize(a, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(a, 0.0, 1.0)


def run_trufor_wrapper(
    image_bgr: np.ndarray,
    backend: BaseInferenceBackend,
    med_roi_masks: List[List[int]] = None,
) -> Dict[str, Any]:
    spec = MODEL_REGISTRY["trufor"]
    h, w = image_bgr.shape[:2]
    tensor = _preprocess_rgb_nchw(image_bgr, spec.input_size)
    outs = backend.infer(spec.triton_model_name, {"image": tensor})
    if not outs:
        return {"model": "trufor", "status": "unavailable_or_stub", "score": 0.0, "confidence": 0.0, "evidences": [], "mask": None}

    vals = list(outs.values())
    prob_map = _extract_prob_map(outs.get("manipulation_map", vals[0]), (h, w))
    prob_map = apply_med_roi_exclusion(prob_map, med_roi_masks or [], scale=1.0)

    conf_map_arr = outs.get("confidence_map", vals[1] if len(vals) > 1 else None)
    model_conf = float(np.mean(_extract_prob_map(conf_map_arr, (h, w)))) * 100.0 if conf_map_arr is not None else 82.0

    peak = float(np.percentile(prob_map, 99.5))
    score = round(peak * 100.0, 2) if peak >= 0.45 else round(peak * 40.0, 2)
    evidences = []
    if peak >= 0.55:
        for box, p_val in extract_hotspot_boxes(prob_map, threshold=0.55, min_area_ratio=0.001, max_boxes=4):
            evidences.append({
                "rule_code": "TRUFOR-MASK-01",
                "layer_name": "combined",
                "severity": "critical" if p_val >= 0.78 else "high",
                "confidence": round(min(97.0, 0.5 * model_conf + 0.5 * p_val * 100.0), 1),
                "bbox": box,
                "role_in_graph": "target",
                "title_fa": "ناحیه دستکاری‌شده شناسایی‌شده توسط TruFor (یادگیری عمیق)",
                "description_fa": f"مدل TruFor احتمال دستکاری پیکسلی {p_val*100:.1f}% (اعتماد مدل {model_conf:.1f}%) را در این ناحیه گزارش کرد.",
                "metadata": {"model": "trufor", "peak_prob": round(p_val, 4), "model_conf": round(model_conf, 2)},
            })

    return {
        "model": "trufor",
        "status": "executed",
        "score": score,
        "confidence": round(model_conf, 2),
        "evidences": evidences,
        "mask": prob_map,
    }


def run_catnet_wrapper(
    image_bgr: np.ndarray,
    backend: BaseInferenceBackend,
    is_jpeg: bool,
    allow_noncommercial: bool = False,
    internally_retrained_models: List[str] = None,
    med_roi_masks: List[List[int]] = None,
) -> Dict[str, Any]:
    if not is_jpeg:
        return {"model": "catnet", "status": "skipped_non_jpeg", "score": 0.0, "confidence": 0.0, "evidences": [], "mask": None}

    eligible, reason = check_license_eligibility("catnet", allow_noncommercial, internally_retrained_models)
    if not eligible:
        return {"model": "catnet", "status": reason, "score": 0.0, "confidence": 0.0, "evidences": [], "mask": None}

    spec = MODEL_REGISTRY["catnet"]
    h, w = image_bgr.shape[:2]
    tensor = _preprocess_rgb_nchw(image_bgr, spec.input_size)
    outs = backend.infer(spec.triton_model_name, {"image": tensor})
    if not outs:
        return {"model": "catnet", "status": "unavailable_or_stub", "score": 0.0, "confidence": 0.0, "evidences": [], "mask": None}

    prob_map = _extract_prob_map(list(outs.values())[0], (h, w))
    prob_map = apply_med_roi_exclusion(prob_map, med_roi_masks or [], scale=1.0)
    peak = float(np.percentile(prob_map, 99.5))
    score = round(peak * 100.0, 2) if peak >= 0.50 else round(peak * 35.0, 2)
    evidences = []
    if peak >= 0.58:
        for box, p_val in extract_hotspot_boxes(prob_map, threshold=0.58, min_area_ratio=0.001, max_boxes=3):
            evidences.append({
                "rule_code": "CATNET-DCT-01",
                "layer_name": "jpeg_grid",
                "severity": "high",
                "confidence": round(min(95.0, p_val * 100.0), 1),
                "bbox": box,
                "role_in_graph": "target",
                "title_fa": "ناهمگونی DCT/JPEG شناسایی‌شده توسط CAT-Net",
                "description_fa": f"مدل تخصصی JPEG (CAT-Net) آثار فشرده‌سازی ناهمگون را با احتمال {p_val*100:.1f}% کشف کرد.",
                "metadata": {"model": "catnet", "peak_prob": round(p_val, 4)},
            })

    return {"model": "catnet", "status": "executed", "score": score, "confidence": 84.0, "evidences": evidences, "mask": prob_map}


def run_safire_wrapper(
    image_bgr: np.ndarray,
    backend: BaseInferenceBackend,
    trigger_safire: bool = True,
    med_roi_masks: List[List[int]] = None,
) -> Dict[str, Any]:
    if not trigger_safire:
        return {"model": "safire", "status": "skipped_low_prior_risk", "score": 0.0, "confidence": 0.0, "evidences": [], "mask": None}

    spec = MODEL_REGISTRY["safire"]
    h, w = image_bgr.shape[:2]
    tensor = _preprocess_rgb_nchw(image_bgr, spec.input_size)
    outs = backend.infer(spec.triton_model_name, {"image": tensor})
    if not outs:
        return {"model": "safire", "status": "unavailable_or_stub", "score": 0.0, "confidence": 0.0, "evidences": [], "mask": None}

    prob_map = _extract_prob_map(list(outs.values())[0], (h, w))
    prob_map = apply_med_roi_exclusion(prob_map, med_roi_masks or [], scale=1.0)
    peak = float(np.percentile(prob_map, 99.5))
    score = round(peak * 100.0, 2) if peak >= 0.50 else round(peak * 35.0, 2)
    evidences = []
    if peak >= 0.58:
        for box, p_val in extract_hotspot_boxes(prob_map, threshold=0.58, min_area_ratio=0.001, max_boxes=4):
            evidences.append({
                "rule_code": "SAFIRE-MULTISOURCE-01",
                "layer_name": "combined",
                "severity": "critical" if p_val >= 0.80 else "high",
                "confidence": round(min(96.0, p_val * 100.0), 1),
                "bbox": box,
                "role_in_graph": "target",
                "title_fa": "ناحیه با منشأ تصویری بیگانه (SAFIRE Multi-Source)",
                "description_fa": f"مدل SAFIRE این بخش را دارای منشأ متفاوت از سند اصلی تشخیص داد (احتمال {p_val*100:.1f}%).",
                "metadata": {"model": "safire", "peak_prob": round(p_val, 4)},
            })

    return {"model": "safire", "status": "executed", "score": score, "confidence": 86.0, "evidences": evidences, "mask": prob_map}


def run_doctamper_adcd_wrapper(
    image_bgr: np.ndarray,
    backend: BaseInferenceBackend,
    med_roi_masks: List[List[int]] = None,
) -> Dict[str, Any]:
    spec = MODEL_REGISTRY["doctamper_adcd"]
    h, w = image_bgr.shape[:2]
    tensor = _preprocess_rgb_nchw(image_bgr, spec.input_size)
    outs = backend.infer(spec.triton_model_name, {"image": tensor})
    if not outs:
        return {"model": "doctamper_adcd", "status": "unavailable_or_stub", "score": 0.0, "confidence": 0.0, "evidences": [], "mask": None}

    prob_map = _extract_prob_map(list(outs.values())[0], (h, w))
    prob_map = apply_med_roi_exclusion(prob_map, med_roi_masks or [], scale=1.0)
    peak = float(np.percentile(prob_map, 99.6))
    score = round(peak * 100.0, 2) if peak >= 0.48 else round(peak * 35.0, 2)
    evidences = []
    if peak >= 0.55:
        for box, p_val in extract_hotspot_boxes(prob_map, threshold=0.55, min_area_ratio=0.0005, max_boxes=4):
            evidences.append({
                "rule_code": "DOCTAMPER-TEXT-01",
                "layer_name": "combined",
                "severity": "critical" if p_val >= 0.78 else "high",
                "confidence": round(min(96.0, p_val * 100.0), 1),
                "bbox": box,
                "role_in_graph": "target",
                "title_fa": "دستکاری ریز متنی در سند (DocTamper / ADCD-Net)",
                "description_fa": f"مدل تخصصی دستکاری متن سند احتمال ویرایش {p_val*100:.1f}% را روی این کلمه/عدد تشخیص داد.",
                "metadata": {"model": "doctamper_adcd", "peak_prob": round(p_val, 4)},
            })

    return {"model": "doctamper_adcd", "status": "executed", "score": score, "confidence": 87.0, "evidences": evidences, "mask": prob_map}


def run_universal_fake_detect_wrapper(
    image_bgr: np.ndarray,
    backend: BaseInferenceBackend,
) -> Dict[str, Any]:
    spec = MODEL_REGISTRY["universal_fake_detect"]
    tensor = _preprocess_rgb_nchw(image_bgr, spec.input_size)
    outs = backend.infer(spec.triton_model_name, {"image": tensor})
    if not outs:
        return {"model": "universal_fake_detect", "status": "unavailable_or_stub", "score": 0.0, "confidence": 0.0, "evidences": [], "mask": None}

    val = float(np.squeeze(list(outs.values())[0]).flatten()[0])
    prob = float(_sigmoid(np.array([val]))[0]) if (val < 0.0 or val > 1.0) else val
    score = round(prob * 100.0, 2) if prob >= 0.55 else round(prob * 25.0, 2)
    evidences = []
    if prob >= 0.65:
        evidences.append({
            "rule_code": "AIGC-GLOBAL-01",
            "layer_name": "combined",
            "severity": "high" if prob >= 0.80 else "medium",
            "confidence": round(min(94.0, prob * 100.0), 1),
            "bbox": [],
            "role_in_graph": "standalone",
            "title_fa": "احتمال تولید یا بازسازی با هوش مصنوعی (UniversalFakeDetect)",
            "description_fa": f"مدل تشخیص تصاویر تولیدی هوش مصنوعی احتمال {prob*100:.1f}% برای وجود محتوای مولد/Diffusion گزارش کرد.",
            "metadata": {"model": "universal_fake_detect", "prob": round(prob, 4)},
        })

    return {"model": "universal_fake_detect", "status": "executed", "score": score, "confidence": 80.0, "evidences": evidences, "mask": None}
