# EDA and model results

The current analysis uses the transformed, minute-level room 413 series in `data/KETI/413/full.csv`.

## Data snapshot

- Complete joined records: **10,923**
- Time span: **2013-08-23 23:05 UTC to 2013-08-31 18:23 UTC**
- PIR movement labels (`pir > 0`): **252 movement (2.31%)**, **10,671 no movement (97.69%)**
- Missing sensor values after joining: **0**
- The original five short sensor CSVs remain in `data/KETI/413/` as the 10-row sample.

The added file comes from a public transformed-data mirror of the KETI smart-building dataset. It contains minute-level aggregated values, rather than the raw sensor samples. Source and attribution details are in `data/KETI/README.md`.

## Model evaluation

The latest Spark LogisticRegression run used a chronological split: **8,730 earlier rows for training** and **2,193 later rows for testing**. Accuracy was **97.13%**, weighted precision **95.87%**, and weighted recall **97.13%**. Of the 2,193 test rows, 58 had movement. Movement precision was **33.33%**, movement recall **8.62%**, and movement F1 **13.70%**.

The majority-class baseline, which predicts no movement for every test row, scored **97.36% accuracy**. The current model is slightly below that baseline and detects only 5 of the 58 movement rows. The larger dataset makes the limitation clear: the current model is not yet useful for movement detection. The split is chronological, so its test set contains later timestamps than the training set.

## EDA visuals

### Sensor readings over time

![Sensor trends](visuals/sensor_trends.svg)

### PIR class balance

![PIR label balance](visuals/pir_label_balance.svg)

### Sensor correlation

![Sensor correlation matrix](visuals/sensor_correlation.svg)

## Files

- `joined_sensor_data.csv`: joined minute-level data used for this EDA.
- `results.json`: snapshot metadata, join audit, summary statistics, PIR class balance, correlations, and latest model metrics.
- `model_evaluation.csv`: metrics appended by `src/model_training.py`.
- `generate_eda.py`: regenerate EDA outputs with `./.venv/Scripts/python.exe analysis/generate_eda.py` in PowerShell.
