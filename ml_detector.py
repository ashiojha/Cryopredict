"""
ML-based cryogenic tank failure detection.

Two models that go beyond simple threshold monitoring:

1. FailureClassifier — binary classification.
   "Is this tank currently healthy or failing?"
   Uses a Random Forest trained on engineered features
   extracted from sliding windows of tank telemetry.

2. TimeToFailurePredictor — regression.
   "If this tank IS failing, how many hours until
   it hits critical temperature?"
   Uses a Gradient Boosted Regressor trained only on
   failing-tank windows where time-to-critical is known.

Both are trained on simulated data (see train.py). They are
designed to be retrained on real clinic data when available —
same feature extraction, same pipeline, just swap the data
source.

Limitations (be honest):
  - Trained on simulated data only.
  - Performance on real tanks is unknown.
  - These complement, not replace, existing alarms.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import joblib
import os

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingRegressor,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    mean_absolute_error,
    r2_score,
)

from features import (
    extract_window_features,
    FEATURE_NAMES,
)


MODEL_DIR = os.path.join(
    os.path.dirname(__file__), "models"
)


@dataclass
class ClassifierResult:
    prediction: str       # "healthy" or "failing"
    confidence: float     # probability of the prediction
    feature_importances: dict  # which features mattered


@dataclass
class TTFResult:
    hours_to_critical: float    # predicted hours
    confidence_band: tuple      # (low, high) estimate
    warning_level: str          # "safe" / "watch" / "urgent"


class FailureClassifier:
    """
    Binary classifier: healthy vs failing.

    Uses Random Forest because:
    - Works well with small datasets
    - Handles feature interactions naturally
    - Gives feature importances (explainability)
    - Resistant to overfitting with proper tuning
    """

    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
        )
        self.is_trained = False

    def train(self, X, y):
        """
        Train on feature matrix X and labels y.

        Parameters
        ----------
        X : array of shape (n_samples, n_features)
        y : array of shape (n_samples,) with 0/1

        Returns
        -------
        dict with train/test metrics
        """
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42,
            stratify=y,
        )
        self.model.fit(X_tr, y_tr)
        self.is_trained = True

        y_pred = self.model.predict(X_te)
        y_prob = self.model.predict_proba(X_te)

        report = classification_report(
            y_te, y_pred, output_dict=True,
            target_names=["healthy", "failing"],
        )

        return {
            "test_samples": len(y_te),
            "report": report,
            "feature_importances": dict(zip(
                FEATURE_NAMES,
                self.model.feature_importances_,
            )),
        }

    def predict(self, features: np.ndarray) -> ClassifierResult:
        """Classify a single observation window."""
        if not self.is_trained:
            raise RuntimeError("Model not trained yet")

        f = features.reshape(1, -1)
        pred = self.model.predict(f)[0]
        proba = self.model.predict_proba(f)[0]

        label = "failing" if pred == 1 else "healthy"
        conf = float(max(proba))

        imps = dict(zip(
            FEATURE_NAMES,
            self.model.feature_importances_,
        ))
        # keep top 5 for readability
        top = dict(sorted(
            imps.items(),
            key=lambda x: x[1],
            reverse=True,
        )[:5])

        return ClassifierResult(
            prediction=label,
            confidence=round(conf, 3),
            feature_importances=top,
        )

    def save(self, path=None):
        if path is None:
            os.makedirs(MODEL_DIR, exist_ok=True)
            path = os.path.join(
                MODEL_DIR, "classifier.joblib"
            )
        joblib.dump(self.model, path)

    def load(self, path=None):
        if path is None:
            path = os.path.join(
                MODEL_DIR, "classifier.joblib"
            )
        self.model = joblib.load(path)
        self.is_trained = True


class TimeToFailurePredictor:
    """
    Regression model: hours until critical temperature.

    Uses Gradient Boosting because:
    - Handles non-linear relationships well
    - Good with heterogeneous features
    - Robust to outliers
    - Gives feature importances
    """

    def __init__(self):
        self.model = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=10,
            learning_rate=0.1,
            random_state=42,
        )
        self.is_trained = False

    def train(self, X, y):
        """
        Train on feature matrix X and TTF values y.

        Only trained on failing-tank samples where
        time-to-critical is finite and > 0.

        Returns
        -------
        dict with train/test metrics
        """
        # filter out infinite TTF (healthy tanks)
        # and zero TTF (already past critical)
        mask = np.isfinite(y) & (y > 0)
        X_f = X[mask]
        y_f = y[mask]

        if len(y_f) < 10:
            raise ValueError(
                "Not enough failing samples to train"
            )

        X_tr, X_te, y_tr, y_te = train_test_split(
            X_f, y_f, test_size=0.2, random_state=42,
        )
        self.model.fit(X_tr, y_tr)
        self.is_trained = True

        y_pred = self.model.predict(X_te)

        return {
            "test_samples": len(y_te),
            "mae_hours": round(
                mean_absolute_error(y_te, y_pred), 1
            ),
            "r2_score": round(
                r2_score(y_te, y_pred), 3
            ),
            "feature_importances": dict(zip(
                FEATURE_NAMES,
                self.model.feature_importances_,
            )),
        }

    def predict(self, features: np.ndarray) -> TTFResult:
        """Predict time-to-critical for one window."""
        if not self.is_trained:
            raise RuntimeError("Model not trained yet")

        f = features.reshape(1, -1)
        pred_h = float(self.model.predict(f)[0])
        pred_h = max(pred_h, 0.0)

        # estimate confidence band from the ensemble
        # by looking at individual tree predictions
        tree_preds = np.array([
            t.predict(f)[0]
            for t in self.model.estimators_.flatten()
        ])
        low = float(np.percentile(tree_preds, 10))
        high = float(np.percentile(tree_preds, 90))
        low = max(low, 0.0)
        high = max(high, pred_h)

        if pred_h > 72:
            level = "safe"
        elif pred_h > 24:
            level = "watch"
        else:
            level = "urgent"

        return TTFResult(
            hours_to_critical=round(pred_h, 1),
            confidence_band=(round(low, 1), round(high, 1)),
            warning_level=level,
        )

    def save(self, path=None):
        if path is None:
            os.makedirs(MODEL_DIR, exist_ok=True)
            path = os.path.join(
                MODEL_DIR, "ttf_regressor.joblib"
            )
        joblib.dump(self.model, path)

    def load(self, path=None):
        if path is None:
            path = os.path.join(
                MODEL_DIR, "ttf_regressor.joblib"
            )
        self.model = joblib.load(path)
        self.is_trained = True
