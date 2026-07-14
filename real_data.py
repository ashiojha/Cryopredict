"""
Real, published cryostorage measurements.

Two things live here:

1. REAL_TANKS -- the actual experimental measurements from the
   induced-vacuum-failure literature. These are REAL numbers from
   real tanks, transcribed from published tables/figures. They are
   used to (a) calibrate the simulator's physics to reality and
   (b) serve as real-data reference points the detector is checked
   against.

2. load_readings_csv() -- ingest a real telemetry CSV (e.g. weight
   logs exported from a lab's monitoring system) so the same
   detector can run on genuine data whenever it becomes available.

Primary source:
  Pomeroy KO, Reed ML, LoManto B, Harris SG, Hazelrigg WB, Kelk DA.
  "Cryostorage tank failures: temperature and volume loss over time
  after induced failure by removal of insulative vacuum."
  J Assist Reprod Genet. 2019;36(11):2271-2278. Table 1 + Figs 2-6.

Secondary source (weight-based early warning, timing figures):
  Michaelson ZP et al. "Early detection of cryostorage tank failure
  using a weight-based monitoring system." JARG 2019;36:655-660.
  (An intact tank loses 10% over ~4.2-4.9 days; a weight alarm at
  10% loss gives ~18 h before the temperature-based threshold.)
"""

from __future__ import annotations
from dataclasses import dataclass
import csv


@dataclass(frozen=True)
class RealTankMeasurement:
    label: str
    model: str
    volume_l: float
    # manufacturer static evaporation rate, litres/DAY
    mfr_evap_l_per_day: float
    # measured intact evaporation rate, litres/DAY (None if not taken)
    measured_evap_l_per_day: float | None
    # evaporation rate AFTER induced vacuum failure, litres/DAY
    failed_evap_l_per_day: float | None
    # hours from vacuum loss to specimen critical temp (-130 C)
    hours_to_critical: float | None
    note: str = ""


# ---- REAL experimental data (Pomeroy 2019, Table 1 + Results) ----
# Transcribed verbatim from the published tables/figures.
REAL_TANKS: list[RealTankMeasurement] = [
    RealTankMeasurement(
        "Tank 1 (small, old)", "Union Carbide LR-31", 30.0,
        mfr_evap_l_per_day=0.34, measured_evap_l_per_day=0.845,
        failed_evap_l_per_day=38.9, hours_to_critical=8.0,
        note="30 L; critical -130 C reached ~8 h post-drill"),
    RealTankMeasurement(
        "Tank 2 (small)", "MVE XC-47/11", 47.0,
        mfr_evap_l_per_day=0.39, measured_evap_l_per_day=0.49,
        failed_evap_l_per_day=19.1, hours_to_critical=27.6,
        note="~18 h to full evaporation; critical ~27.6 h"),
    RealTankMeasurement(
        "Tank 3 (small, racked)", "MVE XC-47/11", 47.0,
        mfr_evap_l_per_day=0.39, measured_evap_l_per_day=None,
        failed_evap_l_per_day=80.0, hours_to_critical=20.0,
        note="had inventory rack; higher rate, critical ~20 h"),
    RealTankMeasurement(
        "Tank 4 (small, failing)", "MVE XC-47/11", 47.0,
        mfr_evap_l_per_day=0.39, measured_evap_l_per_day=18.2,
        failed_evap_l_per_day=None, hours_to_critical=35.0,
        note="not drilled but failing; critical >35 h"),
    RealTankMeasurement(
        "Large storage", "Chart MVE XLC 1840", 669.0,
        mfr_evap_l_per_day=12.5, measured_evap_l_per_day=22.8,
        failed_evap_l_per_day=31.4, hours_to_critical=15.0,
        note="~700 L; ~15 h alarm-to-critical, ~31 h to depletion"),
    RealTankMeasurement(
        "Dry shipper", "MVE SC4/3V", 3.4,
        mfr_evap_l_per_day=0.15, measured_evap_l_per_day=0.15,
        failed_evap_l_per_day=11.3, hours_to_critical=6.0,
        note="tiny; dry within ~5-6 h, critical ~6 h"),
]

# Peak transient rate observed (Fig. 2): a small tank spiked to
# ~90 L/day at 6 h post-failure before declining as it emptied.
REAL_PEAK_SMALL_TANK_L_PER_DAY = 90.0

# Michaelson 2019 timing anchors (real):
#   intact tank: 10% LN2 loss in ~4.2-4.9 days
#   weight-based alarm gives ~18 h before temp threshold
REAL_INTACT_10PCT_LOSS_DAYS = (4.2, 4.9)
REAL_WEIGHT_ALARM_LEAD_H = 18.0


def summary_table() -> str:
    """Human-readable dump of the real measurements."""
    rows = [f"{'tank':28s} {'vol_L':>6s} {'intact_L/d':>11s} "
            f"{'failed_L/d':>11s} {'h_to_crit':>10s}"]
    for t in REAL_TANKS:
        rows.append(
            f"{t.label:28s} {t.volume_l:6.1f} "
            f"{(t.measured_evap_l_per_day or t.mfr_evap_l_per_day):11.2f} "
            f"{(t.failed_evap_l_per_day if t.failed_evap_l_per_day else float('nan')):11.1f} "
            f"{(t.hours_to_critical if t.hours_to_critical else float('nan')):10.1f}")
    return "\n".join(rows)


# ---- real-CSV ingestion for genuine lab telemetry ---------------

def load_readings_csv(path: str):
    """
    Load a real telemetry CSV into the shape the detector expects.

    Expected columns (header row, case-insensitive):
      tank_id, hour, weight_kg   (weight-based logs), OR
      tank_id, hour, boiloff_lph (if rate already computed), plus
      optional temp_c.

    Returns dict: tank_id -> dict with numpy arrays
      {hours, boiloff_rate_lph, temp_c (optional)}.

    If only weight is present, boil-off rate is derived as the
    negative hour-over-hour weight delta converted to litres
    (LN2 density 0.807 kg/L), with refills (weight increases)
    treated as non-negative-rate resets.
    """
    import numpy as np

    LN2_KG_PER_L = 0.807
    by_tank: dict[str, list[dict]] = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        cols = {c.lower(): c for c in reader.fieldnames or []}
        for raw in reader:
            row = {k.lower(): v for k, v in raw.items()}
            tid = row.get("tank_id", "tank_0")
            by_tank.setdefault(tid, []).append(row)

    out = {}
    for tid, rows in by_tank.items():
        rows.sort(key=lambda r: float(r["hour"]))
        hours = np.array([float(r["hour"]) for r in rows])
        temp = None
        if "temp_c" in cols:
            temp = np.array([float(r.get("temp_c", "nan") or "nan")
                             for r in rows])

        if "boiloff_lph" in cols:
            rate = np.array([float(r["boiloff_lph"]) for r in rows])
        elif "weight_kg" in cols:
            w = np.array([float(r["weight_kg"]) for r in rows])
            vol_l = w / LN2_KG_PER_L
            dl = -np.diff(vol_l, prepend=vol_l[0])   # litres lost per step
            dt = np.diff(hours, prepend=hours[0] - 1)
            dt[dt == 0] = 1
            rate = np.clip(dl / dt, 0, None)          # refills -> 0, not neg
        else:
            raise ValueError(
                "CSV must contain 'boiloff_lph' or 'weight_kg' column")

        out[tid] = {"hours": hours, "boiloff_rate_lph": rate,
                    "temp_c": temp}
    return out


if __name__ == "__main__":
    print("REAL published tank measurements (Pomeroy 2019):\n")
    print(summary_table())
