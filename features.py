"""
Feature extraction for ML-based cryogenic tank monitoring.

Converts raw hourly telemetry (boiloff rate, volume, temperature)
into engineered features that capture the patterns a failing tank
exhibits — rising rate trends, increasing variance, accelerating
loss — in a format ML models can learn from.

Each tank's telemetry is turned into one feature vector per
observation window. The window slides forward in time so a single
30-day simulation yields multiple training samples.
"""

from __future__ import annotations
import numpy as np


def _slope(y: np.ndarray) -> float:
    """Least-squares slope of y over its index range."""
    if len(y) < 2:
        return 0.0
    x = np.arange(len(y), dtype=float)
    x -= x.mean()
    y_c = y - y.mean()
    denom = (x * x).sum()
    if denom == 0:
        return 0.0
    return float((x * y_c).sum() / denom)


def _safe_std(arr: np.ndarray) -> float:
    s = float(np.std(arr))
    return s if s > 1e-12 else 1e-12


def extract_window_features(
    boiloff_rate: np.ndarray,
    volume: np.ndarray,
    temp: np.ndarray,
    baseline_rate_median: float,
    baseline_rate_std: float,
) -> np.ndarray:
    """
    Extract features from one observation window.

    Parameters
    ----------
    boiloff_rate : hourly boiloff readings in the window
    volume : hourly volume readings in the window
    temp : hourly temperature readings in the window
    baseline_rate_median : this tank's learned normal rate
    baseline_rate_std : this tank's normal rate spread

    Returns
    -------
    1-D numpy array of features.
    """
    n = len(boiloff_rate)
    half = n // 2
    first_half = boiloff_rate[:half]
    second_half = boiloff_rate[half:]

    bstd = max(baseline_rate_std, 1e-9)
    bmed = max(baseline_rate_median, 1e-9)

    features = [
        # -- rate statistics --
        float(np.mean(boiloff_rate)),
        float(np.median(boiloff_rate)),
        float(np.std(boiloff_rate)),
        float(np.max(boiloff_rate)),
        float(np.min(boiloff_rate)),

        # -- trend: is the rate going up? --
        _slope(boiloff_rate),

        # -- acceleration: is the trend speeding up? --
        float(np.mean(second_half))
        - float(np.mean(first_half)),

        # -- ratio to baseline --
        float(np.mean(boiloff_rate)) / bmed,
        float(np.max(boiloff_rate)) / bmed,

        # -- z-score vs baseline --
        (float(np.mean(boiloff_rate)) - bmed) / bstd,

        # -- variance change --
        _safe_std(second_half) / _safe_std(first_half),

        # -- volume features --
        float(np.mean(volume)),
        _slope(volume),

        # -- temperature features --
        float(np.mean(temp)),
        float(np.max(temp)),
    ]

    return np.array(features, dtype=float)


FEATURE_NAMES = [
    "rate_mean",
    "rate_median",
    "rate_std",
    "rate_max",
    "rate_min",
    "rate_slope",
    "rate_acceleration",
    "rate_to_baseline_ratio",
    "rate_max_to_baseline_ratio",
    "rate_z_score",
    "variance_change_ratio",
    "volume_mean",
    "volume_slope",
    "temp_mean",
    "temp_max",
]


def extract_samples_from_sim(sim_result, window_hours=24,
                              stride_hours=6,
                              baseline_hours=120):
    """
    Slide a window across one tank's simulation and extract
    (features, label, hours_to_critical) at each position.

    Parameters
    ----------
    sim_result : SimResult from the simulator
    window_hours : width of each observation window
    stride_hours : how far the window moves each step
    baseline_hours : initial clean period to learn normal

    Returns
    -------
    features_list : list of 1-D arrays
    labels : list of int (0 = healthy, 1 = failing)
    ttf_list : list of float (hours to critical, or inf)
    """
    rate = sim_result.boiloff_rate_lph
    vol = sim_result.volume_l
    temp = sim_result.temp_c
    n = len(rate)

    # learn baseline from the clean window
    b = rate[:baseline_hours]
    b_med = float(np.median(b))
    b_std = float(np.std(b))

    # determine when the failure actually starts
    fail = sim_result.failure
    if fail.mode == "none":
        fail_start = n + 1  # never
    else:
        fail_start = fail.start_hour

    crit = sim_result.critical_idx

    features_list = []
    labels = []
    ttf_list = []

    start = baseline_hours
    while start + window_hours <= n:
        end = start + window_hours
        f = extract_window_features(
            rate[start:end],
            vol[start:end],
            temp[start:end],
            b_med,
            b_std,
        )

        # label: 1 if the failure has started
        # by the middle of this window
        window_mid = start + window_hours // 2
        label = 1 if window_mid >= fail_start else 0

        # time to critical from window end
        if crit > 0 and end < crit:
            ttf = float(crit - end)
        elif crit > 0 and end >= crit:
            ttf = 0.0
        else:
            ttf = float("inf")

        features_list.append(f)
        labels.append(label)
        ttf_list.append(ttf)

        start += stride_hours

    return features_list, labels, ttf_list
