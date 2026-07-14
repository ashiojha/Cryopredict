# CryoPredict — predictive failure monitoring for LN₂ cryostorage tanks

A prototype that shifts IVF liquid-nitrogen tank monitoring from
**reactive detection** (alarm once the tank is already warming) to
**prediction** (flag the slow evaporation drift that precedes a
gradual vacuum failure, days ahead).

> **Data provenance — read this first.** Two kinds of data are used,
> and they are kept distinct:
>
> - **Real, published measurements** (`real_data.py`): actual
>   experimental numbers from Pomeroy et al. 2019 (J Assist Reprod
>   Genet) — real tank models, volumes, intact and post-failure
>   evaporation rates, and measured hours-to-critical for six real
>   tanks. Plus timing anchors from Michaelson et al. 2019.
> - **Simulated telemetry** (`simulator.py`): per-hour readings are
>   synthetic, because continuous pre-failure telemetry is not
>   public. The simulator's tank sizes and evaporation rates are
>   **calibrated to the real Pomeroy measurements**, and
>   `calibrate.py` checks that it reproduces the published
>   full-to-critical timing for small/shipper tanks to within ~2x.
>
> A loader (`real_data.load_readings_csv`) ingests genuine lab
> weight-logs so the same detector runs on real telemetry whenever
> a lab provides it. This is demonstrated working on a reconstructed
> weight-log in the tests below.

## The problem

When a storage dewar's vacuum insulation fails, the liquid nitrogen
boils off and stored eggs/embryos warm past a critical ~−130 °C,
destroying them. Conventional probe alarms watch **temperature** —
but temperature stays flat near −196 °C until the tank is nearly
empty, so the alarm fires with very little lead time. Published work
on induced tank failures shows temperature-probe alarms may give on
the order of an hour before critical warming.

The insight: a **gradual** vacuum failure lifts the tank's boil-off
**rate** long before the temperature moves. That rate rise is a
precursor a model can catch — if it knows what "normal" looks like
for *that specific tank*.

## Approach

Components, with real-data grounding:

0. **`real_data.py`** — real published tank measurements (Pomeroy
   2019, Table 1 + figures) used to calibrate the simulator, plus a
   CSV loader for genuine lab weight-logs.

1. **`simulator.py`** — physics-grounded telemetry for a population
   of dewars whose sizes and evaporation rates are **calibrated to
   the real Pomeroy tanks**: per-tank baseline boil-off, realistic
   noise, scheduled top-ups, and injectable failure modes
   (`gradual` insulation degradation vs. `sudden` breach).

2. **`detector.py`** —
   - *TemperatureAlarm*: the conventional baseline (trips on temp
     threshold).
   - *EvaporationDriftDetector*: the predictive model. Learns each
     tank's own boil-off baseline (robust median + MAD spread) from a
     clean run-in window, then fires when a smoothed (EWMA) rate
     stays a robust-z above that personal baseline for a sustained
     period. No black box — every trigger is explainable as "this
     tank's rate is N robust-SDs above its own history."

3. **`evaluate.py`** — scores predictive vs. conventional.
   **`calibrate.py`** checks the simulator against the real
   measurements.

## Results

**Calibration against real data** (`python calibrate.py`): setting
the simulator's boil-off to each real tank's published *failed*
evaporation rate, simulated full-to-critical timing matches the
measured values to a median ~1.25x ratio for small-capacity and
shipper tanks (the common clinical case). The large 669 L tank's
slow curve is reported as out of scope rather than fudged.

**Method performance on the calibrated simulator**
(`python evaluate.py`; seed-fixed, reproducible; 200 healthy,
160 gradual, 200 sudden):

| Metric | Result |
|---|---|
| False-alarm rate on healthy tanks | **0%** |
| Gradual-failure detection before critical | **100%** |
| Median lead time gained vs. temperature alarm (gradual) | **~63 h (~2.6 days)** |
| Temperature alarm's own median lead before critical | **~0 h** |

For real-world context, the Pomeroy/Michaelson studies measured a
temperature probe giving roughly **1 h** of warning while
weight/level monitoring gives about **18 h** — the same
signal-timing gap this detector exploits, extended by watching for
*drift* rather than a fixed threshold.

**Honesty on the sudden case.** On a *sudden* breach the detector
fires **at onset**, not before — there is no precursor to predict.
The apparent lead there comes only from watching *rate* instead of
*temperature*; it is early **detection**, not prediction. The
predictive value is specifically for the **gradual** failure mode.
The method is a complement to fast detection systems for sudden
breaches, not a replacement.

![gradual example](outputs/example_gradual.png)

Boil-off rate climbs as the vacuum degrades (green = predictive alarm)
while temperature stays flat at −196 °C until the tank empties
(red = temperature alarm, much later).

## Run it

```
pip install -r requirements.txt
python real_data.py          # print the real published measurements
python calibrate.py          # check simulator vs real measurements
python evaluate.py           # prints + writes outputs/metrics.json
python plots.py              # writes example + gain-distribution PNGs
python test_cryopredict.py   # tests: physics, detector, real-CSV loader
```

## Scope and limitations

- Simulated data only; parameters are order-of-magnitude realistic,
  not calibrated to a specific tank model.
- Targets the **gradual** failure mode; sudden breaches need
  fast-detection hardware.
- The detector is intentionally simple (per-tank robust baseline +
  sustained-drift rule). A production version would fuse multiple
  signals (weight, thermographic, refill cadence, tank age) and
  learn baselines online across a fleet.
- Not a medical device; this is monitoring/reliability tooling that
  sits alongside existing alarms, not a clinical decision system.
