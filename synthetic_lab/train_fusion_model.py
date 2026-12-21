"""CLI Trainer for Layer 5 Calibrated Tabular Fusion Model (XGBoost / LightGBM / Sklearn GBDT)."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT))

from pipeline.l0_audit import run_l0_audit
from pipeline.l1_docsplit import run_l1_docsplit
from pipeline.l2_classical import run_l2_classical
from pipeline.l3_deep import run_l3_deep
from pipeline.l4_doc_specific import run_l4_doc_specific
from pipeline.l5_fusion import (
    FEATURE_NAMES,
    build_evidence_graph,
    compute_l0_alert_score,
    extract_fusion_features,
    feature_dict_to_vector,
    train_and_save_calibrated_fusion,
)
from synthetic_lab.generator import build_regression_suite


def _collect_real_suite_features():
    X_rows, y_rows = [], []
    for sample in build_regression_suite():
        l0 = run_l0_audit(sample.file_bytes, sample.filename, declared_mime=sample.mime_type)
        page = run_l1_docsplit(sample.file_bytes, detected_mime=l0["detected_mime"], generate_dewarp_preview=False)[0]
        l0_jpeg = l0["meta"].get("jpeg") or {}
        is_jpeg = bool(l0_jpeg.get("is_jpeg") or l0["detected_mime"] == "image/jpeg")
        est_q = (l0_jpeg.get("dqt") or {}).get("estimated_quality") or 90
        skew = float((page.get("geometry") or {}).get("global_skew_deg") or 0.0)

        l2 = run_l2_classical(raw_bytes=page["raw_bytes"], med_roi_masks=page.get("med_roi_masks") or [], is_jpeg=is_jpeg, recompress_quality=max(75, min(95, int(est_q))), global_skew_deg=skew)
        l3 = run_l3_deep(raw_bytes=page["raw_bytes"], is_jpeg=is_jpeg, med_roi_masks=page.get("med_roi_masks") or [], backend_mode="local_stub")
        l4 = run_l4_doc_specific(raw_bytes=page["raw_bytes"], med_roi_masks=page.get("med_roi_masks") or [])
        all_evs = l2["evidences"] + l3["evidences"] + l4["evidences"]
        all_links = l2.get("links", []) + l4.get("links", [])
        graph = build_evidence_graph(all_evs, existing_links=all_links)
        l0_score = compute_l0_alert_score(l0["triage_alerts"], ui_wrap_detected=l0["ui_wrap_detected"])
        fdict = extract_fusion_features(l0_score, l2["score"], l3["score"], l4["score"], 0.0, all_evs, graph["metrics"])
        X_rows.append(feature_dict_to_vector(fdict))
        y_rows.append(1 if sample.is_tampered else 0)
    return np.array(X_rows, dtype=np.float64), np.array(y_rows, dtype=np.int32)


def _generate_prior_augmentations(seed: int = 42, n_per_class: int = 120):
    rng = np.random.default_rng(seed)
    idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    X_aug, y_aug = [], []

    for _ in range(n_per_class):
        v = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        mode = int(rng.integers(0, 3))
        if mode == 0:
            v[idx["l0_alert_score"]] = float(rng.uniform(0, 12))
            v[idx["l2_score"]] = float(rng.uniform(0, 14))
        elif mode == 1:
            v[idx["l4_score"]] = float(rng.uniform(18, 28))
            v[idx["glyph_soft_only"]] = 1.0
        else:
            v[idx["l0_alert_score"]] = float(rng.uniform(5, 18))
            v[idx["l45_score"]] = float(rng.uniform(10, 22))
        scores = sorted([v[idx["l0_alert_score"]], v[idx["l2_score"]], v[idx["l3_score"]], v[idx["l4_score"]], v[idx["l45_score"]]], reverse=True)
        v[idx["max_layer_score"]] = scores[0]
        v[idx["second_layer_score"]] = scores[1]
        X_aug.append(v)
        y_aug.append(0)

    strong_slots = [
        ("l0_alert_score", None), ("l2_score", "cmfd_max_conf"), ("l2_score", "void_bg_max_conf"),
        ("l2_score", "skew_blur_max_conf"), ("l2_score", "prn_defect_max_conf"), ("l2_score", "noise_max_conf"),
        ("l3_score", "ai_glyph_or_dl_max_conf"), ("l4_score", "dig_copy_max_conf"), ("l4_score", "glyph_corrob_max_conf"),
        ("l4_score", "row_pair_max_conf"), ("l4_score", "dotline_max_conf"), ("l4_score", "hand_ink_max_conf"),
        ("l4_score", "sign_stamp_max_conf"), ("l45_score", "crossdoc_max_conf"),
    ]
    for _ in range(n_per_class):
        v = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        k_active = int(rng.choice([1, 2, 3], p=[0.45, 0.35, 0.20]))
        for ci in rng.choice(len(strong_slots), size=k_active, replace=False):
            l_key, c_key = strong_slots[int(ci)]
            v[idx[l_key]] = max(v[idx[l_key]], float(rng.uniform(58.0, 96.0)))
            if c_key:
                v[idx[c_key]] = max(v[idx[c_key]], float(rng.uniform(65.0, 96.0)))
        if k_active >= 2:
            v[idx["graph_corroboration_score"]] = float(rng.choice([68.0, 80.0, 100.0]))
        scores = sorted([v[idx["l0_alert_score"]], v[idx["l2_score"]], v[idx["l3_score"]], v[idx["l4_score"]], v[idx["l45_score"]]], reverse=True)
        v[idx["max_layer_score"]] = scores[0]
        v[idx["second_layer_score"]] = scores[1]
        v[idx["firing_layers_count"]] = float(sum(1 for s in scores if s >= 30.0))
        X_aug.append(v)
        y_aug.append(1)

    return np.array(X_aug, dtype=np.float64), np.array(y_aug, dtype=np.int32)


def train_default_fusion_model(output_path: Path, preferred_engine: str = "auto", calibration_method: str = "sigmoid") -> dict:
    X_real, y_real = _collect_real_suite_features()
    X_aug, y_aug = _generate_prior_augmentations(seed=42, n_per_class=120)
    X = np.vstack([X_real, X_aug])
    y = np.concatenate([y_real, y_aug])
    weights = np.concatenate([np.full(len(y_real), 3.0, dtype=np.float64), np.ones(len(y_aug), dtype=np.float64)])
    return train_and_save_calibrated_fusion(X=X, y=y, output_path=output_path, preferred_engine=preferred_engine, calibration_method=calibration_method, sample_weight=weights)


def main():
    parser = argparse.ArgumentParser(description="Train calibrated Layer 5 Fusion model")
    parser.add_argument("--out", default=str(REPO_ROOT / "weights" / "fusion_model.joblib"))
    parser.add_argument("--engine", default="auto", choices=["auto", "xgboost", "lightgbm", "sklearn"])
    parser.add_argument("--calibration", default="sigmoid", choices=["sigmoid", "isotonic"])
    args = parser.parse_args()
    print(json.dumps(train_default_fusion_model(Path(args.out), args.engine, args.calibration), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
