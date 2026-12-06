# flight-delay-prediction-spark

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

## Spark scaling with Random Forest

On one Rivanna node, we ran the same flight-and-weather workload three times each with Spark `local[1]`, `local[4]`, and `local[8]`. The experiment loaded all 578,800 flights and trained on the 438,116 flights from November 1–23. All runs used 12 input partitions, 48 shuffle partitions, and the same 60-tree forest with depth 10 and a feature subset of 0.10. The forest used flight and weather predictors.

| Spark cores | Median total time (s) | Speedup vs. 1 core |
| ---: | ---: | ---: |
| 1 | 252.93 | 1.00× |
| 4 | 80.79 | 3.13× |
| 8 | 58.43 | 4.33× |

Total time covers loading and materializing the Parquet, preprocessing and encoding the training data, and fitting the forest. Timing starts after Spark initialization and ends after fitting. See the [nine individual runs](results/spark_rf_scaling_runs.csv) and the [summary by core count](results/spark_rf_scaling_summary.csv).

With PySpark 4.2.0 and at least eight CPU cores available on one node, run the timing driver with a fresh output directory.

```bash
bash Code/Modeling/benchmark_spark_rf.sh Code/Modeling/benchmark_spark_rf.py \
  data/processed/flights_with_weather.parquet results/spark_rf_scaling_rerun
```
