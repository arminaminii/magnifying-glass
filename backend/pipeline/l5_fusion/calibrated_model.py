"""Layer 5.2b — Calibrated Tabular Fusion Model (XGBoost / LightGBM / Sklearn GBDT + Platt/Isotonic Calibration)."""
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from .features import FEATURE_NAMES, feature_dict_to_vector


def _build_base_estimator(preferred_engine: str = "auto"):
    pref = (preferred_engine or "auto").lower()

    if pref in {"auto", "xgboost"}:
        try:
            from xgboost import XGBClassifier  # type: ignore
            return (
                XGBClassifier(
                    n_estimators=90, max_depth=3, learning_rate=0.08,
                    subsample=0.9, colsample_bytree=0.9, eval_metric="logloss", random_state=42,
                ),
                "xgboost",
            )
        except Exception:
            if pref == "xgboost":
                raise

    if pref in {"auto", "lightgbm"}:
        try:
            from lightgbm import LGBMClassifier  # type: ignore
            return (
                LGBMClassifier(n_estimators=90, max_depth=3, learning_rate=0.08, random_state=42, verbose=-1),
                "lightgbm",
            )
        except Exception:
            if pref == "lightgbm":
                raise

    from sklearn.ensemble import GradientBoostingClassifier
    return (
        GradientBoostingClassifier(
            n_estimators=80, max_depth=3, learning_rate=0.08, subsample=0.9, random_state=42,
        ),
        "sklearn_gbdt",
    )


def train_and_save_calibrated_fusion(
    X: np.ndarray,
    y: np.ndarray,
    output_path: Path,
    preferred_engine: str = "auto",
    calibration_method: str = "sigmoid",
    sample_weight: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    import joblib
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score

    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int32)
    sw_arr = np.asarray(sample_weight, dtype=np.float64) if sample_weight is not None else None
    if X_arr.ndim != 2 or X_arr.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"Expected X shape (N, {len(FEATURE_NAMES)}), got {X_arr.shape}")

    base_est, engine_name = _build_base_estimator(preferred_engine)
    base_for_imp, _ = _build_base_estimator(preferred_engine)
    if sw_arr is not None:
        base_for_imp.fit(X_arr, y_arr, sample_weight=sw_arr)
    else:
        base_for_imp.fit(X_arr, y_arr)

    importances = {}
    if hasattr(base_for_imp, "feature_importances_"):
        raw_imp = np.asarray(base_for_imp.feature_importances_, dtype=np.float64)
        total = float(np.sum(raw_imp)) + 1e-6
        importances = {fname: round(float(val / total), 4) for fname, val in zip(FEATURE_NAMES, raw_imp)}

    min_class_count = int(min(np.sum(y_arr == 0), np.sum(y_arr == 1)))
    cv_folds = max(2, min(5, min_class_count))
    cal_model = CalibratedClassifierCV(estimator=base_est, method=calibration_method, cv=cv_folds)
    if sw_arr is not None:
        cal_model.fit(X_arr, y_arr, sample_weight=sw_arr)
    else:
        cal_model.fit(X_arr, y_arr)

    probs = cal_model.predict_proba(X_arr)[:, 1]
    preds = (probs >= 0.5).astype(np.int32)
    metrics = {
        "train_samples": int(len(y_arr)),
        "positive_samples": int(np.sum(y_arr == 1)),
        "negative_samples": int(np.sum(y_arr == 0)),
        "brier_score": round(float(brier_score_loss(y_arr, probs)), 5),
        "roc_auc": round(float(roc_auc_score(y_arr, probs)), 5) if len(np.unique(y_arr)) == 2 else 1.0,
        "f1_at_0_5": round(float(f1_score(y_arr, preds)), 5),
    }

    artifact = {
        "version": "0.6.0",
        "engine": engine_name,
        "calibration_method": calibration_method,
        "feature_names": list(FEATURE_NAMES),
        "feature_importances": importances,
        "metrics": metrics,
        "model": cal_model,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output_path)
    return {k: v for k, v in artifact.items() if k != "model"}


class CalibratedFusionPredictor:
    def __init__(self, model_path: Optional[Path] = None):
        self.model_path = Path(model_path) if model_path else None
        self._artifact: Optional[Dict[str, Any]] = None
        self._mtime: Optional[float] = None

    def _ensure_loaded(self):
        if not self.model_path or not self.model_path.is_file():
            self._artifact = None
            return
        cur_mtime = self.model_path.stat().st_mtime
        if self._artifact is not None and self._mtime == cur_mtime:
            return
        try:
            import joblib
            art = joblib.load(self.model_path)
            if isinstance(art, dict) and art.get("feature_names") == list(FEATURE_NAMES) and "model" in art:
                self._artifact = art
                self._mtime = cur_mtime
        except Exception:
            self._artifact = None

    @property
    def is_ml_active(self) -> bool:
        self._ensure_loaded()
        return self._artifact is not None

    def _fallback_score(self, feat_dict: Dict[str, float]) -> Tuple[float, str]:
        if feat_dict.get("glyph_soft_only", 0.0) >= 0.5:
            return 22.0, "deterministic_fallback"
        dom = feat_dict.get("max_layer_score", 0.0)
        sec = feat_dict.get("second_layer_score", 0.0)
        g_boost = 0.14 * feat_dict.get("graph_corroboration_score", 0.0) if dom >= 35.0 else 0.0
        raw = dom + (0.16 * sec if sec >= 25.0 else 0.0) + g_boost
        if raw < 5.0:
            raw = 4.0
        return round(min(98.5, raw), 2), "deterministic_fallback"

    def predict(self, feat_dict: Dict[str, float]) -> Dict[str, Any]:
        self._ensure_loaded()
        vec = np.array([feature_dict_to_vector(feat_dict)], dtype=np.float64)

        if self._artifact is None:
            score, engine = self._fallback_score(feat_dict)
            return {
                "calibrated_probability": round(score / 100.0, 4),
                "ml_risk_score": score,
                "engine": engine,
                "calibration_method": "heuristic",
                "top_contributing_features": self._top_active_features(feat_dict, {}),
            }

        model = self._artifact["model"]
        prob = float(model.predict_proba(vec)[0, 1])
        ml_score = round(prob * 100.0, 2)
        importances = self._artifact.get("feature_importances") or {}
        return {
            "calibrated_probability": round(prob, 4),
            "ml_risk_score": ml_score,
            "engine": self._artifact.get("engine", "calibrated_gbdt"),
            "calibration_method": self._artifact.get("calibration_method", "sigmoid"),
            "model_metrics": self._artifact.get("metrics", {}),
            "top_contributing_features": self._top_active_features(feat_dict, importances),
        }

    @staticmethod
    def _top_active_features(feat_dict: Dict[str, float], importances: Dict[str, float]) -> List[Dict[str, Any]]:
        scored = []
        for fname in FEATURE_NAMES:
            val = float(feat_dict.get(fname, 0.0))
            if val <= 0.0 or fname == "glyph_soft_only":
                continue
            imp = float(importances.get(fname, 0.04))
            scored.append({"feature": fname, "value": round(val, 2), "importance": round(imp, 4), "impact": round(val * (0.1 + imp), 2)})
        scored.sort(key=lambda x: x["impact"], reverse=True)
        return scored[:5]


_cached_predictors: Dict[str, CalibratedFusionPredictor] = {}


def get_fusion_predictor(model_path: Optional[Path] = None) -> CalibratedFusionPredictor:
    key = str(model_path or "")
    if key not in _cached_predictors:
        _cached_predictors[key] = CalibratedFusionPredictor(model_path=model_path)
    return _cached_predictors[key]
