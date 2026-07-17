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
python train.py              # train ML models (classifier + TTF)
```

## ML models

In addition to the rule-based drift detector, CryoPredict includes
two ML models trained on simulated tank data:

1. **Failure Classifier** (`ml_detector.FailureClassifier`) —
   Random Forest binary classifier. Asks: "is this tank currently
   healthy or failing?" Trained on sliding-window features extracted
   from simulated telemetry. Achieves 99.9% accuracy on simulated
   test data.

2. **Time-to-Failure Predictor** (`ml_detector.TimeToFailurePredictor`)
   — Gradient Boosted Regressor. Asks: "how many hours until this
   tank hits critical temperature?" Trained only on failing-tank
   windows. Achieves ~43.7 h MAE on simulated test data (R² = 0.535).

Features are extracted by `features.py`, which computes rate
statistics, trend slopes, acceleration, baseline ratios, and
variance changes from sliding windows of hourly telemetry.

**Honest caveat:** both models are trained entirely on simulated
data. The classifier's near-perfect accuracy is expected — the
simulator produces clean, well-separated classes. Real-world
performance will be lower. The TTF predictor's modest R² reflects
the genuine difficulty of predicting exact timing from noisy rate
data. These models are designed to be retrained on real clinic
data when available — same pipeline, different data source.

## Scope and limitations

- Simulated data only; parameters are order-of-magnitude realistic,
  not calibrated to a specific tank model.
- Targets the **gradual** failure mode; sudden breaches need
  fast-detection hardware.
- The rule-based detector is intentionally simple (per-tank robust
  baseline + sustained-drift rule). The ML models extend this with
  pattern recognition and time-to-failure estimation, but are also
  trained on simulated data only.
- ML classifier accuracy (99.9%) is on simulated data with clean
  class separation; expect lower performance on real-world data.
- Not a medical device; this is monitoring/reliability tooling that
  sits alongside existing alarms, not a clinical decision system.

## Roadmap

1. **Data preprocessor** — a standalone script that accepts
   real clinic exports in whatever format they arrive (varying
   column names, timestamps instead of hour offsets, pounds
   instead of kg, irregular intervals, Excel/JSON) and
   normalizes them into the exact CSV schema the loader
   expects (`tank_id, hour, weight_kg`). Keeps the core
   loader simple; new clinic formats only require changes
   to the preprocessor, not the detection pipeline.

2. **Online learning for real-time deployment** — replace
   batch-trained models with continuously updating models
   that learn as new data streams in. Enables adapting to
   tank aging, seasonal evaporation changes, and
   clinic-specific patterns without retraining from scratch.

## References

1. **Pomeroy KO**, Reed ML, LoManto B, Harris SG, Hazelrigg WB,
   Kelk DA. "Cryostorage tank failures: temperature and volume
   loss over time after induced failure by removal of insulative
   vacuum." *J Assist Reprod Genet.* 2019 Nov;36(11):2271-2278.
   DOI: [10.1007/s10815-019-01597-5](https://doi.org/10.1007/s10815-019-01597-5)
   | [Free full text (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6885466/)
   — Source for all tank specifications, evaporation rates, and
   hours-to-critical values in `real_data.py` (Table 1 + Figs 2-6).

2. **Michaelson ZP**, Bondalapati ST, Amrane S, Prosser RW,
   Hill DM, Gaur P, Recio M, Travassos DE, Wolfkamp MD,
   Sadowy S, Thomas C, Forman EJ, Williams Z. "Early detection
   of cryostorage tank failure using a weight-based monitoring
   system." *J Assist Reprod Genet.* 2019 Apr;36(4):655-660.
   DOI: [10.1007/s10815-019-01402-3](https://doi.org/10.1007/s10815-019-01402-3)
   | [Free full text (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6504988/)
   — Source for intact-tank 10% loss timing (~4.2-4.9 days) and
   weight-alarm lead time (~18 h) referenced in `real_data.py`.
