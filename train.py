"""
Training pipeline for CryoPredict ML models.

Generates simulated tank data, extracts features, trains
both the failure classifier and time-to-failure predictor,
evaluates them, and saves the trained models.

ALL TRAINING DATA IS SIMULATED. This pipeline is designed
so that swapping in real clinic data requires only changing
the data source — the feature extraction, model training,
and evaluation steps remain the same.

Run:  python train.py

Outputs:
  models/classifier.joblib    — trained classifier
  models/ttf_regressor.joblib — trained TTF predictor
  outputs/ml_metrics.json     — evaluation results
"""

from __future__ import annotations
import json
import os
import numpy as np

from simulator import (
    make_population,
    simulate_tank,
    FailureEvent,
)
from features import extract_samples_from_sim
from ml_detector import (
    FailureClassifier,
    TimeToFailurePredictor,
)

RNG_SEED = 42
OUT = os.path.join(os.path.dirname(__file__), "outputs")


def generate_training_data(
    n_healthy=200,
    n_gradual=200,
    n_sudden=100,
):
    """
    Generate simulated tank data and extract ML features.

    Returns
    -------
    X : feature matrix (n_samples, n_features)
    y_class : labels (0=healthy, 1=failing)
    y_ttf : hours to critical (inf for healthy)
    """
    rng = np.random.default_rng(RNG_SEED)
    total_hours = 24 * 30

    all_features = []
    all_labels = []
    all_ttf = []

    # ---- healthy tanks ----
    print(f"Simulating {n_healthy} healthy tanks...")
    specs = make_population(n_healthy, rng)
    for s in specs:
        r = simulate_tank(
            s, FailureEvent("none"),
            total_hours, rng,
        )
        feats, labels, ttfs = extract_samples_from_sim(r)
        all_features.extend(feats)
        all_labels.extend(labels)
        all_ttf.extend(ttfs)

    # ---- gradual failures ----
    print(f"Simulating {n_gradual} gradual failures...")
    specs = make_population(n_gradual, rng)
    for s in specs:
        start = int(rng.integers(24 * 8, 24 * 18))
        ramp = int(rng.integers(24 * 2, 24 * 5))
        peak = float(rng.uniform(25, 60))
        fev = FailureEvent(
            "gradual",
            start_hour=start,
            ramp_hours=ramp,
            peak_multiplier=peak,
        )
        r = simulate_tank(s, fev, total_hours, rng)
        if r.critical_idx < 0:
            continue
        feats, labels, ttfs = extract_samples_from_sim(r)
        all_features.extend(feats)
        all_labels.extend(labels)
        all_ttf.extend(ttfs)

    # ---- sudden failures ----
    print(f"Simulating {n_sudden} sudden failures...")
    specs = make_population(n_sudden, rng)
    for s in specs:
        start = int(rng.integers(24 * 8, 24 * 18))
        peak = float(rng.uniform(40, 80))
        fev = FailureEvent(
            "sudden",
            start_hour=start,
            peak_multiplier=peak,
        )
        r = simulate_tank(s, fev, total_hours, rng)
        if r.critical_idx < 0:
            continue
        feats, labels, ttfs = extract_samples_from_sim(r)
        all_features.extend(feats)
        all_labels.extend(labels)
        all_ttf.extend(ttfs)

    X = np.array(all_features)
    y_class = np.array(all_labels)
    y_ttf = np.array(all_ttf)

    print(f"\nTotal samples: {len(y_class)}")
    print(f"  Healthy windows: {(y_class == 0).sum()}")
    print(f"  Failing windows: {(y_class == 1).sum()}")

    return X, y_class, y_ttf


def train_all():
    """Full training pipeline."""
    os.makedirs(OUT, exist_ok=True)

    # ---- generate data ----
    X, y_class, y_ttf = generate_training_data()

    # ---- train classifier ----
    print("\n--- Training Failure Classifier ---")
    clf = FailureClassifier()
    clf_metrics = clf.train(X, y_class)

    print(f"Test samples: {clf_metrics['test_samples']}")
    report = clf_metrics["report"]
    print(f"Healthy  — "
          f"precision: {report['healthy']['precision']:.3f}  "
          f"recall: {report['healthy']['recall']:.3f}")
    print(f"Failing  — "
          f"precision: {report['failing']['precision']:.3f}  "
          f"recall: {report['failing']['recall']:.3f}")
    print(f"Accuracy: {report['accuracy']:.3f}")

    top_feats = sorted(
        clf_metrics["feature_importances"].items(),
        key=lambda x: x[1],
        reverse=True,
    )[:5]
    print("Top features:")
    for name, imp in top_feats:
        print(f"  {name}: {imp:.3f}")

    clf.save()

    # ---- train TTF predictor ----
    print("\n--- Training Time-to-Failure Predictor ---")
    ttf = TimeToFailurePredictor()
    ttf_metrics = ttf.train(X, y_ttf)

    print(f"Test samples: {ttf_metrics['test_samples']}")
    print(f"MAE: {ttf_metrics['mae_hours']:.1f} hours")
    print(f"R² score: {ttf_metrics['r2_score']:.3f}")

    top_feats = sorted(
        ttf_metrics["feature_importances"].items(),
        key=lambda x: x[1],
        reverse=True,
    )[:5]
    print("Top features:")
    for name, imp in top_feats:
        print(f"  {name}: {imp:.3f}")

    ttf.save()

    # ---- save metrics ----
    all_metrics = {
        "note": (
            "ALL MODELS TRAINED ON SIMULATED DATA. "
            "Performance on real tanks is unknown."
        ),
        "classifier": {
            "accuracy": report["accuracy"],
            "healthy_precision": report["healthy"]["precision"],
            "healthy_recall": report["healthy"]["recall"],
            "failing_precision": report["failing"]["precision"],
            "failing_recall": report["failing"]["recall"],
            "top_features": dict(top_feats),
        },
        "time_to_failure": {
            "mae_hours": ttf_metrics["mae_hours"],
            "r2_score": ttf_metrics["r2_score"],
            "top_features": dict(sorted(
                ttf_metrics["feature_importances"].items(),
                key=lambda x: x[1],
                reverse=True,
            )[:5]),
        },
    }

    metrics_path = os.path.join(OUT, "ml_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)

    print(f"\nModels saved to models/")
    print(f"Metrics saved to {metrics_path}")

    return clf, ttf, all_metrics


if __name__ == "__main__":
    train_all()
