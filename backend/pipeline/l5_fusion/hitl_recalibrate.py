"""Layer 5B.1 — HITL Feedback Recalibration Pipeline with Safe Shadow Promotion."""
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from .calibrated_model import train_and_save_calibrated_fusion
from .features import FEATURE_NAMES, feature_dict_to_vector

POSITIVE_VERDICTS = {"confirmed_forgery"}
NEGATIVE_VERDICTS = {"benign_legitimate", "false_positive"}


def collect_hitl_samples(
    feedback_records: List[Dict[str, Any]],
    positive_weight: float = 4.0,
    fp_correction_weight: float = 5.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert AnalystFeedback records ({verdict, feature_vector}) into weighted float64 arrays."""
    X_rows, y_rows, w_rows = [], [], []
    for rec in feedback_records or []:
        verdict = str(rec.get("verdict") or "").strip().lower()
        fvec = rec.get("feature_vector")
        if not isinstance(fvec, dict) or not fvec:
            continue
        if verdict in POSITIVE_VERDICTS:
            label, weight = 1, positive_weight
        elif verdict in NEGATIVE_VERDICTS:
            label = 0
            weight = fp_correction_weight if verdict == "false_positive" else positive_weight
        else:
            continue
        X_rows.append(feature_dict_to_vector(fvec))
        y_rows.append(label)
        w_rows.append(weight)

    if not X_rows:
        return (
            np.empty((0, len(FEATURE_NAMES)), dtype=np.float64),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.float64),
        )
    return (
        np.asarray(X_rows, dtype=np.float64),
        np.asarray(y_rows, dtype=np.int32),
        np.asarray(w_rows, dtype=np.float64),
    )


def recalibrate_with_safety_gate(
    X_base: np.ndarray,
    y_base: np.ndarray,
    w_base: np.ndarray,
    feedback_records: List[Dict[str, Any]],
    active_model_path: Path,
    candidate_model_path: Path,
    max_brier_regression: float = 0.015,
    preferred_engine: str = "auto",
    calibration_method: str = "sigmoid",
    min_hitl_samples: int = 12,
) -> Dict[str, Any]:
    """Train a candidate calibrated model combining base + HITL data and promote only if safe."""
    X_hitl, y_hitl, w_hitl = collect_hitl_samples(feedback_records)
    if len(y_hitl) < min_hitl_samples or len(np.unique(y_hitl)) < 2:
        return {
            "promoted": False,
            "reason": f"insufficient_hitl_samples ({len(y_hitl)} < {min_hitl_samples} or single class)",
            "hitl_samples_used": int(len(y_hitl)),
        }

    X_all = np.vstack([np.asarray(X_base, dtype=np.float64), X_hitl])
    y_all = np.concatenate([np.asarray(y_base, dtype=np.int32), y_hitl])
    w_all = np.concatenate([np.asarray(w_base, dtype=np.float64), w_hitl])

    meta = train_and_save_calibrated_fusion(
        X=X_all,
        y=y_all,
        output_path=candidate_model_path,
        preferred_engine=preferred_engine,
        calibration_method=calibration_method,
        sample_weight=w_all,
    )

    cand_brier = float(meta["metrics"]["brier_score"])
    prev_brier: Optional[float] = None
    active_model_path = Path(active_model_path)

    if active_model_path.is_file():
        try:
            import joblib
            old_art = joblib.load(active_model_path)
            prev_brier = float((old_art.get("metrics") or {}).get("brier_score", 1.0))
        except Exception:
            prev_brier = None

    safe_to_promote = (prev_brier is None) or (cand_brier <= prev_brier + max_brier_regression)
    if safe_to_promote:
        active_model_path.parent.mkdir(parents=True, exist_ok=True)
        Path(candidate_model_path).replace(active_model_path)
    elif Path(candidate_model_path).is_file():
        Path(candidate_model_path).unlink(missing_ok=True)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "promoted": safe_to_promote,
        "hitl_samples_used": int(len(y_hitl)),
        "previous_brier": prev_brier,
        "candidate_brier": cand_brier,
        "metrics": meta["metrics"],
        "engine": meta["engine"],
    }
