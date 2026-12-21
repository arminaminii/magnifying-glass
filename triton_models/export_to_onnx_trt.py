"""CLI Utility: Commercial License Audit, ONNX Export & TensorRT Build Plan for Layer 3 Models.

Usage:
    python triton_models/export_to_onnx_trt.py --audit
    python triton_models/export_to_onnx_trt.py --trtexec-plan --precision fp16
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from pipeline.l3_deep.registry import MODEL_REGISTRY, check_license_eligibility


def print_license_audit(allow_nc: bool, retrained: list):
    print("=== DocForensics Layer 3 Commercial License Audit ===")
    for name, spec in MODEL_REGISTRY.items():
        ok, status = check_license_eligibility(name, allow_nc, retrained)
        flag = "ALLOW" if ok else "BLOCK"
        print(f"[{flag:5s}] {name:22s} | batch={spec.max_batch_size:2d} | {spec.conditional_rule:26s} | {status}")


def print_trtexec_commands(precision: str = "fp16"):
    prec_flag = "--int8 --fp16" if precision == "int8" else "--fp16"
    print(f"=== TensorRT Engine Build Commands ({precision.upper()}) ===")
    for name, spec in MODEL_REGISTRY.items():
        h, w = spec.input_size
        inp_name = "patches" if name == "ai_glyph_01" else "image"
        onnx_path = f"weights/{spec.onnx_filename}"
        plan_path = f"triton_models/{spec.triton_model_name}/1/model.plan"
        cmd = (
            f"trtexec --onnx={onnx_path} --saveEngine={plan_path} {prec_flag} "
            f"--minShapes={inp_name}:1x3x{h}x{w} "
            f"--optShapes={inp_name}:{max(1, spec.max_batch_size // 2)}x3x{h}x{w} "
            f"--maxShapes={inp_name}:{spec.max_batch_size}x3x{h}x{w}"
        )
        print(f"\n# {name} ({spec.role})\n{cmd}")


def main():
    parser = argparse.ArgumentParser(description="DocForensics Layer 3 ONNX/TensorRT Audit & Export Helper")
    parser.add_argument("--audit", action="store_true", help="Run commercial license audit across all models")
    parser.add_argument("--trtexec-plan", action="store_true", help="Print TensorRT trtexec build commands")
    parser.add_argument("--precision", choices=["fp16", "int8"], default="fp16")
    parser.add_argument("--allow-nc", action="store_true", help="Allow non-commercial pretrained weights (dev only)")
    parser.add_argument("--retrained", default="", help="Comma-separated list of internally retrained models")
    args = parser.parse_args()

    retrained = [m.strip() for m in args.retrained.split(",") if m.strip()]
    if args.audit or not args.trtexec_plan:
        print_license_audit(args.allow_nc, retrained)
    if args.trtexec_plan:
        print_trtexec_commands(args.precision)


if __name__ == "__main__":
    main()
