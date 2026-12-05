# flight-delay-prediction-spark

## Processed flight dataset

[`Data/processed/flights.parquet`](Data/processed/flights.parquet) contains **578,800 flights** from the Bureau of Transportation Statistics On-Time Reporting data for **November 1–30, 2018**, based on local flight dates. The source contained 586,231 records. Preprocessing removed 6,254 cancelled flights and 1,177 diverted flights and retained the 17 columns below.

The target `label` comes from BTS `DEP_DEL15`. Label `1` means the flight departed at least 15 minutes late. There are 103,543 positive labels (17.89%) and 475,257 negative labels. Weather data can be joined in a separate step using the origin airport and UTC timestamp.

### Load with PySpark

Run from the repository root with an active Spark session.

```python
spark.conf.set("spark.sql.session.timeZone", "UTC")
flights = spark.read.parquet("Data/processed/flights.parquet")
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

Place the complete 28-column BTS input at `Data/T_ONTIME_REPORTING.csv`. Run [`Code/Data_Preprocessing/bts_flight_preprocessing.ipynb`](Code/Data_Preprocessing/bts_flight_preprocessing.ipynb) with PySpark 4.2.0 and `airportsdata` 20261126. Set `FLIGHT_OUTPUT_PARQUET` to a new path before rerunning when the default output already exists. The notebook writes and reloads the Parquet to verify the schema, row count, label counts, missing values, and timestamp consistency.

Departure conversion uses the origin airport's IANA time zone. When a local scheduled departure falls in the repeated hour at the end of daylight saving time, the notebook uses the earlier UTC instant. This rule affected 13 flights.
