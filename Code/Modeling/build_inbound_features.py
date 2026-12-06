"""Inbound-aircraft features from the raw BTS (prezip) file.

For each flight, find the previous flight flown by the same aircraft (Tail_Number) that landed at this
flight's origin, and describe what is KNOWN about it at prediction time. The prediction time is
HORIZON hours before the scheduled departure (default 2), so nothing observed later is used.

Usage:
  python build_inbound_features.py path/to/bts_2018_11.csv path/to/inbound_features.parquet [--horizon-hours 2]

Output columns (one row per flight key):
  flight_date, OP_UNIQUE_CARRIER, ORIGIN, DEST, CRS_DEP_TIME   (the key, same names as the flights Parquet)
  inbound_status     none      no earlier flight of this aircraft into the origin within 48 h
                     arrived   it had already landed by prediction time (its arrival delay is known)
                     airborne  it had taken off but not landed (its departure delay is known)
                     pending   it had not taken off yet
  inbound_delay_min  arrival delay if arrived, departure delay if airborne, else null
  turnaround_min     scheduled minutes between its scheduled arrival and this flight's scheduled departure

Times: BTS times are local clock times. The previous flight lands at this flight's origin, so its
scheduled arrival and this flight's scheduled departure are both on the origin's clock and can be
compared directly. Its actual arrival is scheduled arrival + ArrDelay, and its actual takeoff is
scheduled arrival - scheduled elapsed time + DepDelay, again on the origin's clock. No time zone
lookup is needed.
"""
import argparse

from pyspark.sql import SparkSession, Window, functions as F

parser = argparse.ArgumentParser()
parser.add_argument("csv", help="raw BTS prezip CSV (CamelCase columns)")
parser.add_argument("out", help="output Parquet path (must not exist)")
parser.add_argument("--horizon-hours", type=float, default=2.0,
                    help="prediction time = scheduled departure minus this many hours")
parser.add_argument("--max-gap-hours", type=float, default=48.0,
                    help="ignore previous flights that landed longer ago than this")
args = parser.parse_args()

spark = SparkSession.builder.appName("inbound-features").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
spark.conf.set("spark.sql.session.timeZone", "UTC")

raw = spark.read.csv(args.csv, header=True, inferSchema=True)
needed = ["FlightDate", "Reporting_Airline", "Tail_Number", "Origin", "Dest", "CRSDepTime", "CRSArrTime",
          "CRSElapsedTime", "DepDelay", "ArrDelay", "Cancelled", "Diverted"]
missing = [c for c in needed if c not in raw.columns]
if missing:
    raise ValueError(f"Missing columns in {args.csv}: {missing}")


def minutes(col):
    """HHMM clock time -> minutes after midnight (2400 becomes 1440, i.e. midnight at the end of the day)."""
    t = F.col(col).cast("int")
    return (t / 100).cast("int") * 60 + t % 100


date_s = F.unix_timestamp(F.to_date(F.col("FlightDate").cast("string"))).cast("long")
dep_min, arr_min = minutes("CRSDepTime"), minutes("CRSArrTime")
flights = (raw.select(
        F.to_date(F.col("FlightDate").cast("string")).alias("flight_date"),
        F.col("Reporting_Airline").alias("OP_UNIQUE_CARRIER"),
        F.upper(F.trim(F.col("Tail_Number"))).alias("tail_no"),
        F.col("Origin").alias("ORIGIN"), F.col("Dest").alias("DEST"),
        F.col("CRSDepTime").cast("int").alias("CRS_DEP_TIME"),
        (date_s + dep_min * 60).alias("dep_s"),
        # an arrival clock time earlier than the departure clock time means the next day
        (date_s + arr_min * 60 + F.when(arr_min < dep_min, 86400).otherwise(0)).alias("arr_s"),
        F.col("CRSElapsedTime").cast("double").alias("elapsed"),
        F.col("DepDelay").cast("double").alias("dep_delay"),
        F.col("ArrDelay").cast("double").alias("arr_delay"),
        F.col("Cancelled").cast("double").alias("cancelled"),
        F.col("Diverted").cast("double").alias("diverted"))
    .where((F.col("cancelled") == 0) & (F.col("diverted") == 0))
    .where(F.col("tail_no").isNotNull() & ~F.col("tail_no").isin("", "UNKNOW", "UNKNOWN"))
    .drop("cancelled", "diverted")
    .withColumn("flight_id", F.monotonically_increasing_id())
    .cache())

key = ["flight_date", "OP_UNIQUE_CARRIER", "ORIGIN", "DEST", "CRS_DEP_TIME"]

cur = flights.select("flight_id", "tail_no", *key, F.col("ORIGIN").alias("cur_origin"), F.col("dep_s").alias("cur_dep_s"))
prev = flights.select(
    F.col("tail_no").alias("p_tail"), F.col("DEST").alias("p_dest"), F.col("arr_s").alias("p_arr_s"),
    F.col("elapsed").alias("p_elapsed"), F.col("dep_delay").alias("p_dep_delay"), F.col("arr_delay").alias("p_arr_delay"))

gap = args.max_gap_hours * 3600
pairs = cur.join(
    prev,
    (cur.tail_no == prev.p_tail) & (cur.cur_origin == prev.p_dest)
    & (prev.p_arr_s <= cur.cur_dep_s) & (prev.p_arr_s >= cur.cur_dep_s - gap),
    "left")
latest = (pairs.withColumn("rk", F.row_number().over(
              Window.partitionBy("flight_id").orderBy(F.desc("p_arr_s"))))
          .where(F.col("rk") == 1))

t_pred = F.col("cur_dep_s") - F.lit(int(args.horizon_hours * 3600))
p_arr_actual = F.col("p_arr_s") + F.col("p_arr_delay") * 60
p_dep_actual = F.col("p_arr_s") - F.col("p_elapsed") * 60 + F.col("p_dep_delay") * 60
has_prev = F.col("p_arr_s").isNotNull()
arrived = has_prev & (p_arr_actual <= t_pred)
airborne = has_prev & ~arrived & (p_dep_actual <= t_pred)

features = latest.select(
    *key,
    F.when(~has_prev, "none").when(arrived, "arrived").when(airborne, "airborne")
     .otherwise("pending").alias("inbound_status"),
    F.when(arrived, F.col("p_arr_delay")).when(airborne, F.col("p_dep_delay")).alias("inbound_delay_min"),
    ((F.col("cur_dep_s") - F.col("p_arr_s")) / 60).alias("turnaround_min"))

# if two flights share the whole key the match to the model's flights would be ambiguous, so drop those keys
dups = features.groupBy(*key).count().where(F.col("count") > 1).select(*key)
features = features.join(dups, key, "left_anti")

features.write.mode("errorifexists").parquet(args.out)

out = spark.read.parquet(args.out)
total, kept = flights.count(), out.count()
print(f"operated flights with a tail number: {total:,}; rows written: {kept:,} ({total - kept:,} ambiguous keys dropped)")
out.groupBy("inbound_status").count().orderBy(F.desc("count")).show()
