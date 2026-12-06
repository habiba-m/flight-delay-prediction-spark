"""Time the fixed flight-and-weather Random Forest used in the Spark scaling experiment."""

import argparse
import csv
from time import perf_counter

from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.feature import Imputer, OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.sql import SparkSession, Window, functions as F

TRAIN_END = "2018-11-23"
FILL_HOURS = 3
NUM_TREES = 60
MAX_DEPTH = 10
FEATURE_SUBSET = "0.10"
BASE_CAT = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]
BASE_NUM = ["dep_hour_local", "DAY_OF_WEEK", "DISTANCE", "CRS_ELAPSED_TIME"]
WEATHER_NUM = ["tmpf", "dwpf", "sknt", "gust", "vsby", "alti", "p01i"]
WEATHER_FLAGS = ["trace_precip", "ifr_or_worse", "precip", "thunder", "winter_wx"]
WEATHER_ALL = WEATHER_NUM + WEATHER_FLAGS + ["flight_cat"]


def fill_weather(frame):
    """Reproduce the benchmark's three-hour look-back within each origin."""
    hour_seconds = F.col("weather_hour_utc").cast("long")
    earlier = (Window.partitionBy("ORIGIN").orderBy(hour_seconds)
               .rangeBetween(-FILL_HOURS * 3600, -1))
    other_cols = [c for c in frame.columns if c not in WEATHER_ALL]
    filled = frame.select(
        *other_cols,
        *[F.coalesce(F.col(c), F.last(F.col(c), ignorenulls=True).over(earlier)).alias(c)
          for c in WEATHER_ALL],
    )
    filled = (filled.withColumn("weather_source",
                               F.when(F.col("weather_matched"), "matched")
                                .when(F.col("tmpf").isNotNull(), "forward_filled")
                                .otherwise("imputed"))
                    .withColumn("flight_cat",
                                F.coalesce(F.col("flight_cat").cast("int").cast("string"), F.lit("unknown"))))
    for c in WEATHER_FLAGS:
        filled = filled.withColumn(c, F.coalesce(F.col(c).cast("int"), F.lit(0)))
    for c in WEATHER_NUM:
        filled = filled.withColumn(c, F.col(c).cast("double"))
    return filled


def prepare_training(frame):
    train = fill_weather(frame).filter(F.col("flight_date") <= TRAIN_END)
    pos_rate = train.agg(F.avg("label")).first()[0]
    train = train.withColumn("w", F.when(F.col("label") == 1, 1 - pos_rate).otherwise(pos_rate)).cache()
    cats = BASE_CAT + ["flight_cat", "weather_source"]
    indexed = [c + "_idx" for c in cats]
    encoded = [c + "_ohe" for c in cats]
    imputed = [c + "_imp" for c in WEATHER_NUM]
    stages = [
        *[StringIndexer(inputCol=c, outputCol=idx, handleInvalid="keep") for c, idx in zip(cats, indexed)],
        OneHotEncoder(inputCols=indexed, outputCols=encoded, handleInvalid="keep"),
        Imputer(inputCols=WEATHER_NUM, outputCols=imputed, strategy="median"),
        VectorAssembler(inputCols=encoded + BASE_NUM + imputed + WEATHER_FLAGS, outputCol="features"),
    ]
    model = Pipeline(stages=stages).fit(train)
    return model.transform(train).select("label", "w", "features").cache()


def run_benchmark(spark, path):
    load_started = perf_counter()
    data = spark.read.parquet(path).cache()
    input_rows = data.count()
    input_partitions = data.rdd.getNumPartitions()
    load_finished = perf_counter()

    required = set(BASE_CAT + BASE_NUM + WEATHER_ALL) | {
        "flight_date", "label", "weather_hour_utc", "weather_matched",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    train = prepare_training(data)
    training_rows = train.count()
    training_partitions = train.rdd.getNumPartitions()
    preparation_finished = perf_counter()

    model = RandomForestClassifier(
        labelCol="label", featuresCol="features", weightCol="w", seed=7,
        numTrees=NUM_TREES, maxDepth=MAX_DEPTH, featureSubsetStrategy=FEATURE_SUBSET,
    ).fit(train)
    training_finished = perf_counter()
    return {
        "master": spark.sparkContext.master,
        "shuffle_partitions": int(spark.conf.get("spark.sql.shuffle.partitions")),
        "input_partitions": input_partitions,
        "training_partitions": training_partitions,
        "input_rows": input_rows,
        "training_rows": training_rows,
        "num_trees": model.getNumTrees,
        "max_depth": MAX_DEPTH,
        "feature_subset": FEATURE_SUBSET,
        "load_seconds": load_finished - load_started,
        "preprocessing_seconds": preparation_finished - load_finished,
        "training_seconds": training_finished - preparation_finished,
        "total_seconds": training_finished - load_started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="flights_with_weather Parquet from the join notebook")
    parser.add_argument("--metrics-out", required=True, help="output CSV for this timing run")
    # Keep the timing driver's original model-script invocation compatible.
    parser.add_argument("--benchmark-rf", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    spark = SparkSession.builder.appName("spark-rf-scaling").getOrCreate()
    try:
        spark.sparkContext.setLogLevel("ERROR")
        spark.conf.set("spark.sql.session.timeZone", "UTC")
        result = run_benchmark(spark, args.path)
        with open(args.metrics_out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(result))
            writer.writeheader()
            writer.writerow(result)
        print(result)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
