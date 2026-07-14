"""
Liquid-nitrogen cryostorage tank simulator.

Generates synthetic-but-physically-grounded telemetry for a
population of storage dewars. This is the data source for the
predictive model, used because real pre-failure telemetry is
scarce and closely held. Everything here is SIMULATED and is
labelled as such wherever it surfaces to a user.

Physical grounding (kept simple and documented so the
assumptions are auditable):

  - An intact dewar loses LN2 at a low, roughly constant baseline
    rate set by vacuum insulation, size, and ambient heat leak.
    Expressed as a fractional daily boil-off of usable volume.
  - Fill level follows a sawtooth: staff top up when the tank
    drops below a refill threshold (scheduled top-ups).
  - GRADUAL vacuum degradation: insulation slowly fails, so the
    boil-off rate ramps up over hours-to-days before the liquid
    is gone and the internal temperature leaves the -196 C
    plateau. This is the failure mode the model targets.
  - SUDDEN vacuum breach: boil-off jumps almost instantly.
    Included as a contrast the predictive approach CANNOT help
    with (no precursor drift) so we report that honestly.
  - Temperature sits near -196 C while liquid remains, then rises
    once the tank is nearly dry. A conventional alarm fires when
    temperature crosses a critical threshold (~ -130 C).

Units: volume in litres, time in hours, one reading per hour.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

CRITICAL_TEMP_C = -130.0   # vitrified samples at risk above this
PLATEAU_TEMP_C = -196.0    # LN2 boiling point at 1 atm


@dataclass
class TankSpec:
    tank_id: str
    capacity_l: float
    baseline_boiloff_frac: float   # fractional volume lost per day, intact
    refill_to_frac: float = 0.95
    refill_every_hours: int = 48   # scheduled top-up cadence (~3x/week)
    start_fill_frac: float = 0.9
    age_years: float = 3.0


@dataclass
class FailureEvent:
    mode: str                 # "none" | "gradual" | "sudden"
    start_hour: int = 0
    ramp_hours: int = 72      # gradual: 1x -> peak over this many hours
    peak_multiplier: float = 300.0


@dataclass
class SimResult:
    tank_id: str
    hours: np.ndarray
    volume_l: np.ndarray
    boiloff_rate_lph: np.ndarray   # litres/hour (the key signal)
    temp_c: np.ndarray
    fill_frac: np.ndarray
    refilled: np.ndarray
    failure: FailureEvent
    capacity_l: float
    critical_idx: int = -1         # first hour temp >= critical, else -1
    meta: dict = field(default_factory=dict)


def _temp_from_fill(fill_frac: float) -> float:
    """Cold near the plateau while liquid remains; steep rise as
    the tank empties (probes read cold until LN2 is nearly gone)."""
    if fill_frac > 0.08:
        return PLATEAU_TEMP_C + 2.0 * (1.0 - min(fill_frac, 1.0))
    frac = max(fill_frac, 0.0) / 0.08
    ambient = 20.0
    return ambient + (PLATEAU_TEMP_C + 2.0 - ambient) * frac


def simulate_tank(spec: TankSpec, failure: FailureEvent,
                  total_hours: int = 24 * 30,
                  rng: np.random.Generator | None = None) -> SimResult:
    """Run one tank forward in time and return its telemetry."""
    if rng is None:
        rng = np.random.default_rng()

    n = total_hours
    vol = np.zeros(n)
    rate = np.zeros(n)
    temp = np.zeros(n)
    fillf = np.zeros(n)
    refilled = np.zeros(n, dtype=int)

    base_lph = spec.capacity_l * spec.baseline_boiloff_frac / 24.0
    age_factor = 1.0 + 0.03 * max(spec.age_years - 3.0, 0.0)
    base_lph *= age_factor

    v = spec.capacity_l * spec.start_fill_frac
    critical_idx = -1

    for t in range(n):
        mult = 1.0
        if failure.mode == "gradual" and t >= failure.start_hour:
            prog = (t - failure.start_hour) / max(failure.ramp_hours, 1)
            prog = min(prog, 1.0)
            mult = 1.0 + (failure.peak_multiplier - 1.0) * (prog ** 1.5)
        elif failure.mode == "sudden" and t >= failure.start_hour:
            mult = failure.peak_multiplier

        noise = rng.normal(1.0, 0.05)
        this_lph = base_lph * mult * max(noise, 0.1)
        v = max(v - this_lph, 0.0)

        # Scheduled top-up: staff refill on a fixed cadence (e.g.
        # Mon/Wed/Fri), NOT the instant the level drops. A healthy
        # tank is always topped before it runs low; a failing tank
        # boils off between scheduled fills and can empty. Only top
        # up if there is still liquid to preserve continuity -- once
        # the tank has warmed past critical, refilling is moot.
        if (t > 0 and t % spec.refill_every_hours == 0
                and v > 0.02 * spec.capacity_l):
            v = spec.capacity_l * spec.refill_to_frac
            refilled[t] = 1

        ff = v / spec.capacity_l
        tc = _temp_from_fill(ff)

        vol[t] = v
        rate[t] = this_lph
        fillf[t] = ff
        temp[t] = tc

        if critical_idx == -1 and tc >= CRITICAL_TEMP_C:
            critical_idx = t

    return SimResult(
        tank_id=spec.tank_id, hours=np.arange(n), volume_l=vol,
        boiloff_rate_lph=rate, temp_c=temp, fill_frac=fillf,
        refilled=refilled, failure=failure, capacity_l=spec.capacity_l,
        critical_idx=critical_idx,
        meta={"base_lph": base_lph, "age_factor": age_factor},
    )


_TANK_TYPES = [
    # Calibrated to Pomeroy 2019, Table 1 (real measured tanks).
    # (capacity_l, daily_boiloff_frac, age_years)
    # daily_boiloff_frac = intact L/day / capacity_l, from the paper.
    (30.0,  0.028, 8.0),   # Union Carbide LR-31: 0.845 L/d / 30 L
    (47.0,  0.010, 6.0),   # MVE XC-47/11:        ~0.49 L/d / 47 L
    (47.0,  0.010, 6.0),
    (669.0, 0.034, 5.0),   # Chart MVE 1840:      22.8 L/d / 669 L
    (3.4,   0.044, 3.0),   # MVE SC4/3V shipper:  0.15 L/d / 3.4 L
]


def make_population(n_tanks: int, rng: np.random.Generator):
    """A mix of realistic tank specs drawn from common types."""
    specs = []
    for i in range(n_tanks):
        cap, frac, age = _TANK_TYPES[i % len(_TANK_TYPES)]
        specs.append(TankSpec(
            tank_id=f"tank_{i:03d}",
            capacity_l=round(cap * rng.normal(1.0, 0.05), 1),
            baseline_boiloff_frac=max(frac * rng.normal(1.0, 0.10), 0.003),
            age_years=round(max(0.5, age + rng.normal(0.0, 1.0)), 1),
            start_fill_frac=rng.uniform(0.82, 0.95),
            refill_every_hours=48,
        ))
    return specs
