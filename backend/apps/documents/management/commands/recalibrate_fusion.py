"""Management command: safely recalibrate Layer 5 Fusion model from accumulated HITL AnalystFeedback."""
import json
import sys
from pathlib import Path
import numpy as np
from django.conf import settings
from django.core.management.base import BaseCommand
from apps.documents.models import AnalystFeedback
from pipeline.l5_fusion.hitl_recalibrate import recalibrate_with_safety_gate


class Command(BaseCommand):
    help = "Safely recalibrate Layer 5 Fusion model using accumulated HITL AnalystFeedback."

    def add_arguments(self, parser):
        parser.add_argument("--min-samples", type=int, default=12)
        parser.add_argument("--engine", default="auto", choices=["auto", "xgboost", "lightgbm", "sklearn"])
        parser.add_argument("--calibration", default="sigmoid", choices=["sigmoid", "isotonic"])

    def handle(self, *args, **options):
        repo_root = Path(settings.REPO_ROOT)
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from synthetic_lab.train_fusion_model import _collect_real_suite_features, _generate_prior_augmentations

        qs = AnalystFeedback.objects.select_related("page").exclude(page__feature_vector={})
        records = [
            {"verdict": fb.verdict, "feature_vector": fb.page.feature_vector}
            for fb in qs
        ]
        X_real, y_real = _collect_real_suite_features()
        X_aug, y_aug = _generate_prior_augmentations(seed=42, n_per_class=120)
        X_base = np.vstack([X_real, X_aug])
        y_base = np.concatenate([y_real, y_aug])
        w_base = np.concatenate([np.full(len(y_real), 3.0, dtype=np.float64), np.ones(len(y_aug), dtype=np.float64)])

        active_path = Path(settings.FUSION_MODEL_PATH)
        cand_path = active_path.with_suffix(".candidate.joblib")
        result = recalibrate_with_safety_gate(
            X_base=X_base,
            y_base=y_base,
            w_base=w_base,
            feedback_records=records,
            active_model_path=active_path,
            candidate_model_path=cand_path,
            preferred_engine=options["engine"],
            calibration_method=options["calibration"],
            min_hitl_samples=options["min_samples"],
        )
        self.stdout.write(json.dumps(result, indent=2, ensure_ascii=False))
