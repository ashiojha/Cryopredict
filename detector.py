"""
Detectors.

Two detectors run over the same telemetry so we can measure the
gain of the predictive approach against current practice:

1. TemperatureAlarm  -- the conventional baseline. Fires when the
   internal temperature crosses a critical threshold. This is what
   most probe-based systems do today: it only trips once the LN2 is
   nearly gone, giving very little lead time.

2. EvaporationDriftDetector -- the predictive model. It learns each
   tank's OWN normal boil-off rate during a clean run-in window,
   then flags when the recent smoothed rate departs from that
   personal baseline by more than a tolerance expressed in the
   tank's own natural variability (robust z-score on an EWMA of the
   rate). Because gradual vacuum degradation lifts the boil-off rate
   well before the tank empties, this fires early -- the whole thesis.

The detector is deliberately simple and transparent: no black box,
every trigger is explainable as "this tank's rate is N robust-SDs
above its own baseline, sustained for K hours."
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from simulator import CRITICAL_TEMP_C


@dataclass
class Detection:
    fired: bool
    fire_idx: int   # hour index of alarm, or -1 if never fired


def temperature_alarm(temp_c: np.ndarray,
                      threshold_c: float = CRITICAL_TEMP_C,
                      warn_margin_c: float = 15.0) -> Detection:
    """
    Conventional alarm. Real probe alarms are often set a little
    below the critical temp to buy a sliver of lead time, so we let
    it trip at (threshold - warn_margin), e.g. ~ -145 C. Even so it
    only moves once the tank is nearly empty.
    """
    trip = threshold_c - warn_margin_c
    idx = np.argmax(temp_c >= trip)
    if temp_c[idx] >= trip:
        return Detection(True, int(idx))
    return Detection(False, -1)


def _ewma(x: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty_like(x, dtype=float)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out


@dataclass
class DriftConfig:
    baseline_hours: int = 24 * 5   # clean run-in to learn "normal"
    ewma_alpha: float = 0.05       # smoothing on the rate signal
    z_threshold: float = 6.0       # robust-SDs above baseline to flag
    sustain_hours: int = 6         # must stay over threshold this long
    min_baseline_sd_frac: float = 0.05  # floor on SD to avoid div-by-0


def evaporation_drift_detector(boiloff_lph: np.ndarray,
                               refilled: np.ndarray | None = None,
                               cfg: DriftConfig | None = None) -> Detection:
    """
    Per-tank predictive detector.

    Steps:
      - smooth the raw hourly boil-off with an EWMA (kills spikes).
      - from the run-in window, estimate a robust baseline (median)
        and robust spread (MAD -> SD) of the smoothed rate.
      - compute a robust z-score of the smoothed rate thereafter.
      - fire when z stays above z_threshold for sustain_hours.
    """
    if cfg is None:
        cfg = DriftConfig()

    smooth = _ewma(boiloff_lph, cfg.ewma_alpha)

    b = smooth[:cfg.baseline_hours]
    med = np.median(b)
    mad = np.median(np.abs(b - med))
    sd = 1.4826 * mad                      # MAD -> Gaussian-equiv SD
    sd = max(sd, cfg.min_baseline_sd_frac * max(med, 1e-6))

    z = (smooth - med) / sd

    over = z > cfg.z_threshold
    # require the condition to hold for sustain_hours consecutively,
    # and only after the run-in window
    run = 0
    for t in range(cfg.baseline_hours, len(z)):
        if over[t]:
            run += 1
            if run >= cfg.sustain_hours:
                return Detection(True, int(t - cfg.sustain_hours + 1))
        else:
            run = 0
    return Detection(False, -1)
