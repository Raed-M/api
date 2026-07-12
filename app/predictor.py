from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .errors import ModelUnavailableError

logger = logging.getLogger(__name__)


class ChurnPredictor:
    def __init__(self, artifacts_dir: str | Path | None = None):
        self.artifacts_dir = Path(artifacts_dir or Path(__file__).resolve().parent.parent / 'artifacts')
        self.model = None
        self.metadata = None

    def load(self) -> None:
        model_path = self.artifacts_dir / 'model.joblib'
        metadata_path = self.artifacts_dir / 'metadata.json'
        if not model_path.exists() or not metadata_path.exists():
            raise ModelUnavailableError('Model artifacts were not found')

        self.model = joblib.load(model_path)
        self.metadata = json.loads(metadata_path.read_text())
        logger.info('Loaded model %s version %s', self.metadata.get('model_name'), self.metadata.get('version'))

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.model is None or self.metadata is None:
            raise ModelUnavailableError('Model is not loaded')

        df = pd.DataFrame([payload])
        probability = float(self.model.predict_proba(df)[0, 1])
        label = 'churned' if probability >= self.metadata.get('threshold', 0.5) else 'retained'
        return {
            'churn_probability': probability,
            'label': label,
            'threshold': self.metadata.get('threshold', 0.5),
            'model_version': self.metadata.get('version', 'unknown'),
        }

    def explain(self, payload: dict[str, Any], top_n: int = 3) -> list[dict[str, Any]]:
        if self.model is None or self.metadata is None:
            raise ModelUnavailableError('Model is not loaded')

        importances = getattr(self.model.named_steps['clf'], 'feature_importances_', None)
        if importances is None:
            return []

        feature_names = self.model.named_steps['preprocess'].get_feature_names_out()
        ranked = sorted(
            zip(feature_names, importances),
            key=lambda item: item[1],
            reverse=True,
        )
        return [
            {'feature': name, 'importance': round(float(score), 4)}
            for name, score in ranked[:top_n]
        ]
