# flight-delay-prediction-spark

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

Run [`Code/Data_Preprocessing/bts_flight_preprocessing.ipynb`](Code/Data_Preprocessing/bts_flight_preprocessing.ipynb) with PySpark 4.2.0 and `airportsdata` 20261126. The notebook maps PREZIP columns such as `FlightDate`, `Reporting_Airline`, and `Origin` to `FL_DATE`, `OP_UNIQUE_CARRIER`, and `ORIGIN`. Set `FLIGHT_INPUT_CSV` to use another compatible CSV, or `FLIGHT_OUTPUT_PARQUET` to write to a new path when the default output exists. The notebook reloads the Parquet to verify the schema, row count, label counts, missing values, and timestamps.

Departure conversion uses the origin airport's IANA time zone. When a local scheduled departure falls in the repeated hour at the end of daylight saving time, the notebook uses the earlier UTC instant. This rule affected 13 flights.

## Flights with origin airport weather

[`data/processed/flights_with_weather.parquet`](data/processed/flights_with_weather.parquet) contains the same **578,800 flights** and **33 columns**. It retains the 17 flight columns and adds weather observations, derived features, and match metadata. The departure-delay target and label counts are unchanged.

Weather comes from Iowa Environmental Mesonet ASOS/METAR reports for the 30 busiest BTS origin airports. The archive contains 27,473 reports from October 31 through December 1, 2018, in UTC. [IEM weather data and field descriptions](https://mesonet.agron.iastate.edu/request/download.phtml)

### Matching rule and coverage

For each station and UTC hour, keep the last observation in that hour. Left-join flights by `ORIGIN` and `date_trunc('hour', sched_dep_utc) - INTERVAL 1 HOUR`. This uses the complete UTC timestamp, so a flight at 00:20 UTC uses the last observation from 23:00 through 23:59 UTC on the previous day. Weather features remain null when no report matches.

| Coverage | Flights |
| --- | ---: |
| All flights retained | 578,800 |
| Matched to weather | 373,566 (64.54% of all flights) |
| Matched at the 30 covered origins | 373,566 of 374,485 (99.75%) |
| Unmatched at a covered origin | 919 |
| Outside the weather station coverage | 204,315 |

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

Use the ASOS CSVs generated by the [PR #2](https://github.com/habiba-m/flight-delay-prediction-spark/pull/2) download script in `data/raw/weather/`.

```bash
uv run python scripts/download_weather.py --start 2018-10-31 --end 2018-12-02 --stations $(cat data_config/top30_airports.txt)
```

If you have the group's `weather_top30_2018-10-31_2018-12-02.zip`, place it in `data/raw/weather/`. The notebook uses that archive when present. Run [`Code/Data_Preprocessing/bts_weather_join.ipynb`](Code/Data_Preprocessing/bts_weather_join.ipynb) with PySpark 4.2.0. Set `WEATHER_JOIN_OUTPUT` to a new path when rerunning an existing export. The notebook reloads the result to verify that flight and label counts are preserved and every matched observation falls in the required UTC hour.

A full rerun from the PREZIP CSV and extracted ASOS files reproduced both published Parquet datasets row for row.

## Data
uv run python scripts/download_bts.py --years 2018 --months 11
uv run python scripts/download_weather.py --start 2018-10-31 --end 2018-12-02 --stations $(cat data_config/top30_airports.txt)
