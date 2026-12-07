# flight-delay-prediction-spark

## Spark Random Forest

The Random Forest uses the same feature sets, weather imputation, class weights, and temporal split as the shared weather model at commit `f8051e9`. It trains on November 1–23, 2018 (438,116 flights), and evaluates on November 24–30 (140,684 flights). Both configurations use a classification threshold of 0.50.

With flight, weather, congestion, and inbound aircraft features, the two configurations produced the following results on the same test set.

| Random Forest | Trees | Max depth | Feature subset | ROC-AUC | PR-AUC | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 60 | 10 | 0.10 | 0.783 | 0.509 | 0.419 | 0.663 | 0.513 |
| Tuned | 60 | 14 | 0.30 | 0.801 | 0.589 | 0.483 | 0.619 | 0.543 |

Tuning compared six configurations using three expanding training windows with validation periods November 13–16, 17–20, and 21–23. The selected configuration increased mean validation PR-AUC from 0.447 to 0.544 before being refit on the full training period. The CSVs include [initial results for all four feature sets](https://github.com/habiba-m/flight-delay-prediction-spark/blob/main/results/random_forest_f8051e9_metrics.csv), [validation scores by fold](https://github.com/habiba-m/flight-delay-prediction-spark/blob/main/results/random_forest_f8051e9_rolling_validation.csv), and [tuned test results and the confusion matrix](https://github.com/habiba-m/flight-delay-prediction-spark/blob/main/results/random_forest_f8051e9_tuned_metrics.csv).

Use the joined weather Parquet from [PR #3](https://github.com/habiba-m/flight-delay-prediction-spark/pull/3). The two-hour cutoff applies to inbound aircraft observations. The reported metrics use weather from the previous complete UTC hour before departure, which can include observations made after the two-hour cutoff. A strictly two-hour forecast requires weather matched at the prediction cutoff and a fresh evaluation.

Run from the repository root with PySpark 4.2.0 and a fresh output path for the inbound Parquet. Pass `--random-forest` to include the initial Random Forest in the Logistic Regression and GBT comparison. Use `--random-forest-only` to reproduce the initial Random Forest results.

```bash
spark-submit --master 'local[8]' --driver-memory 16g --conf spark.sql.shuffle.partitions=48 \
  src/build_inbound_features.py data/raw/bts/bts_2018_11.csv \
  data/processed/inbound_features.parquet --horizon-hours 2
spark-submit --master 'local[8]' --driver-memory 16g --conf spark.sql.shuffle.partitions=48 \
  src/weather_model.py data/processed/flights_with_weather.parquet \
  --inbound data/processed/inbound_features.parquet --random-forest-only \
  --metrics-out results/random_forest_f8051e9_rerun.csv
```

Reuse the inbound Parquet to rerun tuning and evaluate the selected configuration.

```bash
spark-submit --master 'local[12]' --driver-memory 24g --conf spark.sql.shuffle.partitions=48 \
  src/weather_model.py data/processed/flights_with_weather.parquet \
  --inbound data/processed/inbound_features.parquet --tune-rf \
  --rf-validation-out results/random_forest_f8051e9_rolling_validation_rerun.csv \
  --metrics-out results/random_forest_f8051e9_tuned_rerun.csv
```

## Data
```bash
uv run python scripts/download_bts.py --years 2018 --months 11
curl -L -o data/external/ourairports_airports.csv https://davidmegginson.github.io/ourairports-data/airports.csv
uv run python scripts/build_station_map.py
uv run python scripts/download_weather.py --start 2018-10-31 --end 2018-12-02
```

Station IDs: BTS uses IATA codes; IEM uses FAA IDs in the lower 48 and ICAO IDs elsewhere.
`scripts/build_station_map.py` builds the mapping from OurAirports (downloaded YYYY-MM-DD).
Because OurAirports reflects current codes, not 2018's, PBI (since recoded to DJT) is set by
hand in the script. PSE has no IEM data for Nov 2018 and is left to the fill step.
Weather files have an `airport` column (BTS code) added before IEM's `station` column; join on `airport`.