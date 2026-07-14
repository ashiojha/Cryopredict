"""
Tests. Run:  python -m pytest test_cryopredict.py -q
(or just: python test_cryopredict.py)

These lock in the two properties the whole project rests on:
  1. Physics sanity: healthy tanks never reach critical; gradual and
     sudden failures do.
  2. Detector behaviour: no false alarm on healthy tanks; genuine
     early firing on gradual failures; and the honest fact that the
     sudden case is detected AT onset (not predicted before it).
"""

import numpy as np
from simulator import (TankSpec, FailureEvent, simulate_tank,
                       make_population)
from detector import (evaporation_drift_detector, temperature_alarm,
                      DriftConfig)

H = 24 * 30


def _tank():
    return TankSpec("t", capacity_l=230.0, baseline_boiloff_frac=0.008,
                    age_years=8.0, start_fill_frac=0.9)


def test_healthy_never_critical():
    r = simulate_tank(_tank(), FailureEvent("none"), H,
                      np.random.default_rng(0))
    assert r.critical_idx == -1
    assert r.fill_frac.min() > 0.3  # stays topped up


def test_gradual_reaches_critical():
    fev = FailureEvent("gradual", start_hour=200, ramp_hours=72,
                       peak_multiplier=300)
    r = simulate_tank(_tank(), fev, H, np.random.default_rng(0))
    assert r.critical_idx > 200


def test_sudden_reaches_critical_fast():
    fev = FailureEvent("sudden", start_hour=200, peak_multiplier=60)
    r = simulate_tank(_tank(), fev, H, np.random.default_rng(0))
    assert r.critical_idx > 200
    # sudden empties faster than a slow gradual ramp
    assert r.critical_idx - 200 < 24 * 4


def test_no_false_alarm_on_healthy_population():
    rng = np.random.default_rng(3)
    specs = make_population(60, rng)
    fired = 0
    for s in specs:
        r = simulate_tank(s, FailureEvent("none"), H, rng)
        d = evaporation_drift_detector(r.boiloff_rate_lph, r.refilled)
        fired += int(d.fired)
    assert fired == 0, f"{fired} healthy tanks false-alarmed"


def test_gradual_predicts_before_temperature_alarm():
    rng = np.random.default_rng(4)
    fev = FailureEvent("gradual", start_hour=24 * 10, ramp_hours=24 * 4,
                       peak_multiplier=300)
    r = simulate_tank(_tank(), fev, H, rng)
    pred = evaporation_drift_detector(r.boiloff_rate_lph, r.refilled)
    temp = temperature_alarm(r.temp_c)
    assert pred.fired and temp.fired
    # genuine prediction: fires before the tank warms to critical
    assert pred.fire_idx < r.critical_idx
    # and meaningfully earlier than the temperature alarm
    assert temp.fire_idx - pred.fire_idx > 24  # >1 day earlier


def test_sudden_is_detected_at_onset_not_before():
    # Honest property: on a sudden breach the detector cannot predict;
    # it fires at (not before) the onset hour.
    rng = np.random.default_rng(5)
    onset = 400
    fev = FailureEvent("sudden", start_hour=onset, peak_multiplier=60)
    r = simulate_tank(_tank(), fev, H, rng)
    pred = evaporation_drift_detector(r.boiloff_rate_lph, r.refilled)
    assert pred.fired
    assert pred.fire_idx >= onset  # not before onset -> no true precursor


def test_real_data_loads():
    from real_data import REAL_TANKS, REAL_WEIGHT_ALARM_LEAD_H
    assert len(REAL_TANKS) == 6
    # a known real value: the large tank's failed rate
    large = [t for t in REAL_TANKS if t.volume_l > 200][0]
    assert abs(large.failed_evap_l_per_day - 31.4) < 0.1
    assert REAL_WEIGHT_ALARM_LEAD_H == 18.0


def test_simulator_calibrated_to_real_small_tanks():
    # The simulator, set to a real tank's failed rate, should land
    # in the right regime (hours, not days) for small tanks.
    from calibrate import simulate_real_tank
    from real_data import REAL_TANKS
    rng = np.random.default_rng(0)
    for t in REAL_TANKS:
        if t.volume_l <= 200 and t.hours_to_critical:
            sim_h = simulate_real_tank(t, rng)
            if sim_h is None:
                continue
            ratio = sim_h / t.hours_to_critical
            assert 0.4 < ratio < 2.5, f"{t.label} ratio {ratio}"


def test_real_csv_loader_reconstructs_rate(tmp_path=None):
    # Write a tiny weight-log and confirm the loader turns weight
    # deltas into a boil-off rate the detector can consume.
    import csv, os, tempfile
    from real_data import load_readings_csv
    d = tempfile.mkdtemp()
    p = os.path.join(d, "w.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tank_id", "hour", "weight_kg"])
        # steady loss then a fast drop
        wt = 60.0
        for h in range(50):
            wt -= 0.1 if h < 30 else 2.0
            w.writerow(["T", h, round(wt, 3)])
    data = load_readings_csv(p)["T"]
    assert len(data["hours"]) == 50
    # later (fast-drop) rate must exceed early (slow) rate
    assert data["boiloff_rate_lph"][40] > data["boiloff_rate_lph"][10]


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        fn()
        print("ok  ", fn.__name__)
        passed += 1
    print(f"\n{passed}/{len(fns)} tests passed")
