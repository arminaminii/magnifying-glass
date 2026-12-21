"""Layer 3.1 — Deep Learning Model Registry, IMDLBenCo Mapping & Commercial License Audit Gate."""
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ModelSpec:
    name: str
    triton_model_name: str
    onnx_filename: str
    role: str
    input_size: Tuple[int, int]  # (H, W)
    max_batch_size: int
    license_name: str
    commercial_safe_pretrained: bool
    requires_internal_retrain_for_prod: bool
    imdlbenco_name: str
    conditional_rule: str
    notes: str


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "trufor": ModelSpec(
        name="trufor",
        triton_model_name="trufor",
        onnx_filename="trufor.onnx",
        role="backbone_pixel_mask_and_confidence",
        input_size=(512, 512),
        max_batch_size=8,
        license_name="Academic / Custom UNINA (Verify before commercial launch)",
        commercial_safe_pretrained=True,
        requires_internal_retrain_for_prod=False,
        imdlbenco_name="TruFor",
        conditional_rule="always",
        notes="Primary manipulation mask + confidence map backbone (Noiseprint++ + Transformer).",
    ),
    "catnet": ModelSpec(
        name="catnet",
        triton_model_name="catnet",
        onnx_filename="catnet.onnx",
        role="jpeg_dct_grid_forensics",
        input_size=(512, 512),
        max_batch_size=8,
        license_name="CC BY-NC 4.0 (Pretrained weights are Non-Commercial!)",
        commercial_safe_pretrained=False,
        requires_internal_retrain_for_prod=True,
        imdlbenco_name="CAT_Net",
        conditional_rule="jpeg_only",
        notes="Blocked in commercial mode unless internally retrained (CATNET_INTERNALLY_RETRAINED=true).",
    ),
    "safire": ModelSpec(
        name="safire",
        triton_model_name="safire",
        onnx_filename="safire.onnx",
        role="multi_source_partitioning",
        input_size=(512, 512),
        max_batch_size=4,
        license_name="Code: Apache-2.0 | Weights: CC BY 4.0",
        commercial_safe_pretrained=True,
        requires_internal_retrain_for_prod=False,
        imdlbenco_name="SAFIRE",
        conditional_rule="suspicious_or_random_audit",
        notes="Segments image into distinct source origins (paper / pasted digit / stamp / signature).",
    ),
    "doctamper_adcd": ModelSpec(
        name="doctamper_adcd",
        triton_model_name="doctamper_adcd",
        onnx_filename="doctamper_adcd.onnx",
        role="compressed_document_text_manipulation",
        input_size=(512, 512),
        max_batch_size=8,
        license_name="Apache-2.0 / Research (Audit checkpoint license before commercial deploy)",
        commercial_safe_pretrained=True,
        requires_internal_retrain_for_prod=False,
        imdlbenco_name="DocTamper_ADCD",
        conditional_rule="always",
        notes="Specialized for tiny document text edits under multi-quality JPEG compression.",
    ),
    "universal_fake_detect": ModelSpec(
        name="universal_fake_detect",
        triton_model_name="universal_fake_detect",
        onnx_filename="universal_fake_detect.onnx",
        role="aigc_diffusion_detector",
        input_size=(224, 224),
        max_batch_size=16,
        license_name="MIT / Apache-2.0",
        commercial_safe_pretrained=True,
        requires_internal_retrain_for_prod=False,
        imdlbenco_name="UniversalFakeDetect",
        conditional_rule="always",
        notes="Detects Diffusion/SD/Inpainting AI-generated regions without retraining.",
    ),
    "ai_glyph_01": ModelSpec(
        name="ai_glyph_01",
        triton_model_name="ai_glyph_01",
        onnx_filename="ai_glyph_01.onnx",
        role="persian_ai_glyph_distortion",
        input_size=(128, 128),
        max_batch_size=32,
        license_name="Proprietary Internal (Trained on synthetic_lab Persian glyphs)",
        commercial_safe_pretrained=True,
        requires_internal_retrain_for_prod=False,
        imdlbenco_name="Custom_AI_Glyph_01",
        conditional_rule="always",
        notes="Detects melted/garbled Persian glyph strokes & diffusion halos; has built-in CPU analytical fallback.",
    ),
}


def check_license_eligibility(
    model_name: str,
    allow_noncommercial: bool = False,
    internally_retrained_models: List[str] = None,
) -> Tuple[bool, str]:
    """Verify whether a model may execute under current commercial compliance policy."""
    spec = MODEL_REGISTRY.get(model_name)
    if spec is None:
        return False, f"Unknown model '{model_name}'"
    retrained = {m.strip().lower() for m in (internally_retrained_models or []) if m.strip()}
    if spec.commercial_safe_pretrained or (model_name.lower() in retrained):
        return True, "eligible"
    if allow_noncommercial:
        return True, "allowed_by_noncommercial_override"
    return False, f"blocked_noncommercial_license ({spec.license_name})"


def export_registry_audit_dict() -> Dict[str, dict]:
    return {
        k: {
            "triton_model_name": v.triton_model_name,
            "onnx_filename": v.onnx_filename,
            "role": v.role,
            "input_size": list(v.input_size),
            "max_batch_size": v.max_batch_size,
            "license": v.license_name,
            "commercial_safe_pretrained": v.commercial_safe_pretrained,
            "requires_internal_retrain_for_prod": v.requires_internal_retrain_for_prod,
            "imdlbenco_name": v.imdlbenco_name,
            "conditional_rule": v.conditional_rule,
            "notes": v.notes,
        }
        for k, v in MODEL_REGISTRY.items()
    }
