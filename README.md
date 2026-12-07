# Predicting U.S. Flight Delays with Spark
 
DS 7200 final project (University of Virginia). We predict whether a U.S. flight will depart at least 15 minutes late, using BTS flight records (November 2018), IEM airport weather, and the previous flight of the same aircraft. Everything runs in PySpark/MLlib on UVA's Rivanna cluster. We also measure how the pipeline scales with cores, data size, and Spark settings.
 
## Headline results
 
Train: November 1–23 (438,116 flights). Test: November 24–30 (140,684 flights). Test ROC-AUC:
 
| Feature set | Logistic regression | GBT |
| --- | ---: | ---: |
| Schedule | 0.655 | 0.627 |
| + Weather | 0.674 | 0.640 |
| + Congestion | 0.671 | 0.646 |
| + Inbound aircraft | 0.756 | 0.797 |
 
With inbound aircraft features, the tuned random forest reaches ROC-AUC 0.801 (PR-AUC 0.589). Scaling: 16 cores run 7.5× faster than 1 core on 13.9M rows.
 
## Repository layout
 
| Folder | Contents |
| --- | --- |
| `scripts/` | Data download and station-map scripts |
| `data_config/` | Airport and weather station lists |
| `notebooks/` | Preprocessing, weather join, exploration, results analysis |
| `src/` | Models, inbound features, benchmarks, plotting, `.sbatch` jobs |
| `results/` | Metrics and benchmark CSVs |
| `figures/` | Report figures |
| `data/` | Raw and processed data (not tracked by git) |
 
## Install
 
The project uses Python with PySpark 4.2.0 (Java is required for Spark). Install the dependencies from the repository root:
 
```bash
uv sync
```
 
Without `uv`, create a virtual environment and run `pip install -r requirements.txt`. Run commands below with `uv run` (or from the activated environment).
 
## Order to run
 
1. Download the data (next section).
2. `notebooks/bts_flight_preprocessing.ipynb` builds `data/processed/flights.parquet`.
3. `notebooks/bts_weather_join.ipynb` builds `data/processed/flights_with_weather.parquet`.
4. `src/build_inbound_features.py` builds the inbound aircraft features.
5. `src/weather_model.py` trains logistic regression, GBT, and random forest.
6. `src/benchmark.py` and the `.sbatch` jobs time the pipeline; `src/plot_results.py` draws the figures.
 
## Download the data
 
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
 
## Processed flight dataset
 
[`data/processed/flights.parquet`](data/processed/flights.parquet) contains **578,800 flights** from the Bureau of Transportation Statistics On-Time Reporting data for **November 1–30, 2018**, based on local flight dates. The source contained 586,231 records. Preprocessing removed 6,254 cancelled flights and 1,177 diverted flights and retained the 17 columns below.
 
The target `label` comes from BTS `DEP_DEL15`. Label `1` means the flight departed at least 15 minutes late. There are 103,543 positive labels (17.89%) and 475,257 negative labels. Weather data can be joined in a separate step using the origin airport and UTC timestamp.
 
### Load with PySpark
 
Run from the repository root with an active Spark session.
 
```python
spark.conf.set("spark.sql.session.timeZone", "UTC")
flights = spark.read.parquet("data/processed/flights.parquet")
flights.printSchema()
```
 
### Schema
 
| Column | Spark type | Meaning |
| --- | --- | --- |
| `flight_date` | `date` | Original local flight date |
| `sched_dep_local` | `timestamp_ntz` | Scheduled departure in the origin airport's local time |
| `sched_dep_utc` | `timestamp` | Scheduled departure instant, displayed in UTC with the session setting above |
| `dep_hour_utc` | `int` | Scheduled departure hour in UTC, 0–23 |
| `dep_hour_local` | `int` | Scheduled departure hour in local time, 0–23 |
| `DAY_OF_WEEK` | `int` | BTS weekday, Monday = 1 and Sunday = 7 |
| `OP_UNIQUE_CARRIER` | `string` | Operating carrier code |
| `ORIGIN` | `string` | Origin airport code |
| `ORIGIN_STATE_ABR` | `string` | Origin state or territory abbreviation |
| `origin_tz` | `string` | IANA time zone for the origin airport |
| `DEST` | `string` | Destination airport code |
| `DEST_STATE_ABR` | `string` | Destination state or territory abbreviation |
| `CRS_DEP_TIME` | `int` | Scheduled local departure in BTS HHMM format |
| `CRS_ARR_TIME` | `int` | Scheduled local arrival in BTS HHMM format |
| `CRS_ELAPSED_TIME` | `double` | Scheduled flight duration in minutes |
| `DISTANCE` | `double` | Flight distance in miles |
| `label` | `int` | Binary departure delay indicator |
 
### Reproduce the export
 
Use the BTS download script from [PR #2](https://github.com/habiba-m/flight-delay-prediction-spark/pull/2) to create `data/raw/bts/bts_2018_11.csv`.
 
```bash
uv run python scripts/download_bts.py --years 2018 --months 11
```
 
Run [`notebooks/bts_flight_preprocessing.ipynb`](notebooks/bts_flight_preprocessing.ipynb) with PySpark 4.2.0 and `airportsdata` 20261126. The notebook maps PREZIP columns such as `FlightDate`, `Reporting_Airline`, and `Origin` to `FL_DATE`, `OP_UNIQUE_CARRIER`, and `ORIGIN`. Set `FLIGHT_INPUT_CSV` to use another compatible CSV, or `FLIGHT_OUTPUT_PARQUET` to write to a new path when the default output exists. The notebook reloads the Parquet to verify the schema, row count, label counts, missing values, and timestamps.
 
Departure conversion uses the origin airport's IANA time zone. When a local scheduled departure falls in the repeated hour at the end of daylight saving time, the notebook uses the earlier UTC instant. This rule affected 13 flights.
 
## Flights with origin airport weather
 
[`data/processed/flights_with_weather.parquet`](data/processed/flights_with_weather.parquet) contains the same **578,800 flights** and **33 columns**. It retains the 17 flight columns and adds weather observations, derived features, and match metadata. The departure-delay target and label counts are unchanged.
 
Weather comes from Iowa Environmental Mesonet ASOS/METAR reports covering 344 of the 345 BTS origin airports. The mapped archive contains 351,102 reports from October 31 through December 1, 2018, in UTC. The download uses an IATA-to-IEM station map and adds the original BTS code in `airport`. [IEM data and field descriptions](https://mesonet.agron.iastate.edu/request/download.phtml) · [Station map](https://github.com/habiba-m/flight-delay-prediction-spark/blob/56316f6199be7c14bb02ce1777472f1ad2e45697/data_config/iem_station_ids.csv)
 
### Matching rule and coverage
 
For each BTS `airport` and UTC hour, keep the last observation in that hour. Left-join flight `ORIGIN` to weather `airport` and match `date_trunc('hour', sched_dep_utc) - INTERVAL 1 HOUR`. For example, a flight at 00:20 UTC uses the last report from 23:00 through 23:59 UTC on the previous day. An IEM station can have a different code, such as `PANC` for BTS airport `ANC`. Weather features remain null when no report matches. The export uses a departure-relative window. A model with an earlier prediction deadline must match weather at that deadline.
 
| Coverage | Flights |
| --- | ---: |
| All flights retained | 578,800 |
| Matched to weather | 576,601 (99.62% of all flights) |
| Matched at the 344 covered origins | 576,601 of 578,742 (99.63%) |
| Unmatched at a covered origin | 2,141 |
| Outside the weather coverage (PSE) | 58 |
 
### Added columns
 
| Columns | Spark type | Meaning |
| --- | --- | --- |
| `weather_hour_utc`, `weather_obs_utc` | `timestamp` | Start of the requested UTC hour and timestamp of the chosen report |
| `weather_matched` | `boolean` | Whether a report matched the flight |
| `tmpf`, `dwpf` | `double` | Air temperature and dew point in °F |
| `sknt`, `gust` | `double` | Wind speed and gust in knots |
| `vsby`, `alti`, `p01i` | `double` | Visibility in miles, altimeter setting in inches of mercury, and hourly precipitation in inches |
| `trace_precip` | `boolean` | Whether the report recorded trace precipitation |
| `flight_cat` | `int` | Ceiling and visibility category from 0 (VFR) through 4 (LIFR) |
| `ifr_or_worse`, `precip`, `thunder`, `winter_wx` | `int` | Flags for IFR or worse, any precipitation, thunderstorms, and winter weather |
 
Trace precipitation is stored as `p01i = 0.0` with `trace_precip = true` and `precip = 1`. A missing gust value is set to zero for a matched report when its raw METAR contains no gust group. Some matched reports still have missing individual weather fields.
 
### Load or reproduce the join
 
```python
spark.conf.set("spark.sql.session.timeZone", "UTC")
flights_with_weather = spark.read.parquet("data/processed/flights_with_weather.parquet")
```
 
Place `weather_2018-11_all_airports.zip` in `data/raw/weather/`, or put the mapped ASOS station CSVs directly in that directory. To recreate the mapped input, use the downloader and station map in this repository. [Mapped weather downloader](https://github.com/habiba-m/flight-delay-prediction-spark/blob/56316f6199be7c14bb02ce1777472f1ad2e45697/scripts/download_weather.py)
 
```bash
uv run python scripts/download_weather.py --start 2018-10-31 --end 2018-12-02
```
 
Run [`notebooks/bts_weather_join.ipynb`](notebooks/bts_weather_join.ipynb) with PySpark 4.2.0. Set `WEATHER_JOIN_INPUT` to select a different equally formatted CSV directory or ZIP archive and `WEATHER_JOIN_OUTPUT` to choose a new output path. The notebook checks for malformed CSV rows, mismatched airport codes, and conflicting observations at the same airport and timestamp. It reloads the result to verify row counts, labels, and the UTC match window.
 
The full rerun preserved all 578,800 original 17-column flight rows and matched 203,035 more flights than the earlier Top 30 snapshot. Among the remaining gaps, PSE had no reports and RNO had 299 flights with no report in the required previous hour.
 
## Logistic regression and GBT
 
`src/weather_model.py` trains logistic regression and GBT on four cumulative feature sets: schedule, + weather, + congestion, + inbound aircraft. Results are in `results/results_extended.csv`. `results/results_h1.csv`, `results_h3.csv`, `results_h4.csv` and `results_h6.csv` hold the prediction-horizon sweep, where the inbound cut-off is 1, 3, 4 and 6 hours before departure. The figures `figures/auc_by_feature_set.png` and `figures/auc_vs_horizon.png` summarize them.
 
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
 
## Scalability
 
`src/benchmark.py` times one fixed job (read the data, build features, fit logistic regression, evaluate) on a single 16-core Rivanna node in Spark local mode. It is submitted with `src/run_benchmarks.sbatch` and `src/run_benchmarks_large.sbatch`. Raw timings are in `results/scaling_*.csv`; `src/plot_results.py` draws `figures/scaling_*.png`.
 
On 13.9M rows (November repeated 24 times), run time falls from 138.3 s on 1 core to 18.5 s on 16 cores:
 
| Cores | 2 | 4 | 8 | 16 |
| --- | ---: | ---: | ---: | ---: |
| Speedup | 1.86× | 3.19× | 5.33× | 7.47× |
| Efficiency | 93% | 80% | 67% | 47% |
 
On the original one-month data, speedup flattens at about 1.9× because the job is too small to keep more cores busy. Run time grows linearly with data size, about 2.6 s per additional million rows. Shuffle partitions had no effect (6.2 to 6.3 s). Repartitioning to 16 helped slightly, while 256 partitions doubled the time (13.2 s). Parquet read about 25% faster than CSV, about 6% faster overall. Larger inputs repeat November, so they measure speed, not model quality.
 