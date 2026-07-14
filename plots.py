"""
Plots for the writeup. Generates:
  - example_gradual.png : one gradual-failure tank, showing boil-off
    rate + temperature with the predictive alarm and the temperature
    alarm marked, so the lead-time gain is visible at a glance.
  - example_healthy.png : a healthy tank (no alarm) for contrast.
  - gain_distribution.png : histogram of hours-earlier the predictive
    detector fires across all gradual failures.

All data SIMULATED.
"""

from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulator import (TankSpec, FailureEvent, simulate_tank, make_population,
                       CRITICAL_TEMP_C)
from detector import (evaporation_drift_detector, temperature_alarm,
                      DriftConfig)

OUT = os.path.join(os.path.dirname(__file__), "outputs")
INK = "#12343b"
PRED = "#2a7f62"
TEMP = "#c0392b"


def _example_gradual(rng):
    s = TankSpec("tank_demo", capacity_l=230.0, baseline_boiloff_frac=0.008,
                 age_years=8.0, start_fill_frac=0.9)
    fev = FailureEvent("gradual", start_hour=24 * 12, ramp_hours=24 * 4,
                       peak_multiplier=300.0)
    r = simulate_tank(s, fev, 24 * 30, rng)
    pred = evaporation_drift_detector(r.boiloff_rate_lph, r.refilled)
    temp = temperature_alarm(r.temp_c)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    d = r.hours / 24.0

    ax1.plot(d, r.boiloff_rate_lph, color=INK, lw=0.9)
    ax1.set_ylabel("Boil-off rate (L/h)")
    ax1.set_title("Gradual vacuum failure — SIMULATED", loc="left",
                  fontweight="bold")

    ax2.plot(d, r.temp_c, color=INK, lw=1.1)
    ax2.axhline(CRITICAL_TEMP_C, color="#888", ls=":", lw=1)
    ax2.text(0.2, CRITICAL_TEMP_C + 3, "critical −130 °C",
             color="#666", fontsize=8)
    ax2.set_ylabel("Internal temp (°C)")
    ax2.set_xlabel("Days")

    for ax in (ax1, ax2):
        if pred.fired:
            ax.axvline(pred.fire_idx / 24.0, color=PRED, lw=1.6)
        if temp.fired:
            ax.axvline(temp.fire_idx / 24.0, color=TEMP, lw=1.6)

    if pred.fired and temp.fired:
        gain = temp.fire_idx - pred.fire_idx
        ax1.text(pred.fire_idx / 24.0, ax1.get_ylim()[1] * 0.9,
                 f" predictive\n +{gain} h earlier", color=PRED,
                 fontsize=9, va="top")
        ax1.text(temp.fire_idx / 24.0, ax1.get_ylim()[1] * 0.55,
                 " temp alarm", color=TEMP, fontsize=9, va="top")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "example_gradual.png"), dpi=130)
    plt.close(fig)


def _example_healthy(rng):
    s = TankSpec("tank_ok", capacity_l=120.0, baseline_boiloff_frac=0.011,
                 age_years=4.0, start_fill_frac=0.9)
    r = simulate_tank(s, FailureEvent("none"), 24 * 30, rng)
    d = r.hours / 24.0
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(d, r.boiloff_rate_lph, color=INK, lw=0.9)
    ax.set_title("Healthy tank, scheduled top-ups — SIMULATED",
                 loc="left", fontweight="bold")
    ax.set_ylabel("Boil-off rate (L/h)")
    ax.set_xlabel("Days")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "example_healthy.png"), dpi=130)
    plt.close(fig)


def _gain_distribution(rng):
    specs = make_population(300, rng)
    gains = []
    for s in specs:
        start = int(rng.integers(24 * 8, 24 * 16))
        ramp = int(rng.integers(24 * 2, 24 * 5))
        fev = FailureEvent("gradual", start_hour=start, ramp_hours=ramp,
                           peak_multiplier=float(rng.uniform(25, 60)))
        r = simulate_tank(s, fev, 24 * 30, rng)
        if r.critical_idx < 0:
            continue
        pred = evaporation_drift_detector(r.boiloff_rate_lph, r.refilled)
        temp = temperature_alarm(r.temp_c)
        if pred.fired and temp.fired and pred.fire_idx < r.critical_idx:
            gains.append((temp.fire_idx - pred.fire_idx) / 24.0)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(gains, bins=24, color=PRED, edgecolor="white")
    med = float(np.median(gains))
    ax.axvline(med, color=INK, lw=1.5)
    ax.text(med, ax.get_ylim()[1] * 0.9, f" median {med:.1f} d",
            color=INK, fontsize=10)
    ax.set_title("Lead time gained over temperature alarm — SIMULATED",
                 loc="left", fontweight="bold")
    ax.set_xlabel("Days earlier the predictive detector fires")
    ax.set_ylabel("Gradual-failure tanks")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "gain_distribution.png"), dpi=130)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(11)
    _example_gradual(rng)
    _example_healthy(rng)
    _gain_distribution(rng)
    print("wrote plots to", OUT)


if __name__ == "__main__":
    main()
