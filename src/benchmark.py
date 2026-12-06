"""Scalability benchmark: time the same Spark job while changing one setting at a time.

The job is read -> feature pipeline -> logistic regression fit -> evaluate, on the flights data
(flight-only features, so it works for any month). Each run appends one row to --results.

Usage (local mode, N cores on one node):
  python benchmark.py data/processed/flights.parquet --cores 4 --results results.csv
Settings you can vary (one per experiment):
  --cores N               local[N]; on Rivanna match it to --cpus-per-task
  --shuffle-partitions P  spark.sql.shuffle.partitions
  --repartition P         repartition the data to P partitions after reading (0 = leave as read)
  --format parquet|csv    read the same data stored as Parquet or CSV (csv is created if missing)
  --replicate K           stack the data K times to simulate K months (use real months when you have them)
  --repeat R              repeat the run R times (default 3); results has one row per repeat
"""
import argparse
import csv
import os
import shutil
import time
from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.sql import SparkSession, functions as F

p = argparse.ArgumentParser()
p.add_argument("path", help="flights Parquet (the output of the preprocessing notebook)")
p.add_argument("--cores", type=int, default=4)
p.add_argument("--shuffle-partitions", type=int, default=200)
p.add_argument("--repartition", type=int, default=0)
p.add_argument("--format", choices=["parquet", "csv"], default="parquet")
p.add_argument("--replicate", type=int, default=1)
p.add_argument("--repeat", type=int, default=3)
p.add_argument("--driver-memory", default="8g")
p.add_argument("--label", default="", help="free-text name for this experiment")
p.add_argument("--results", default="benchmark_results.csv")
p.add_argument("--csv-dir", default=None, help="where to keep the CSV copy (default: next to the Parquet)")
args = p.parse_args()

CAT = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]
NUM = ["dep_hour_local", "DAY_OF_WEEK", "DISTANCE", "CRS_ELAPSED_TIME"]
COLS = ["flight_date"] + CAT + NUM + ["label"]
TRAIN_END = "2018-11-23"

spark = (SparkSession.builder.appName("scaling-benchmark")
         .master(f"local[{args.cores}]")
         .config("spark.driver.memory", args.driver_memory)
         .config("spark.sql.shuffle.partitions", args.shuffle_partitions)
         .config("spark.ui.enabled", "false")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

source = args.path
if args.format == "csv":
    csv_path = Path(args.csv_dir or Path(args.path).parent) / (Path(args.path).stem + "_csv")
    if not csv_path.exists():
        spark.read.parquet(args.path).select(*COLS).write.option("header", True).csv(str(csv_path))
    source = str(csv_path)


def load():
    if args.format == "csv":
        df = spark.read.csv(source, header=True, inferSchema=True)
    else:
        df = spark.read.parquet(source)
    df = df.select(*COLS)
    if args.replicate > 1:
        df = _stack(df, args.replicate)
    if args.repartition:
        df = df.repartition(args.repartition)
    return df


def _stack(df, k):
    out = df
    for _ in range(k - 1):
        out = out.unionByName(df)
    return out


def timed(fn):
    t = time.perf_counter()
    value = fn()
    return value, time.perf_counter() - t


def one_run():
    t_all = time.perf_counter()
    df = load()
    df = df.where(F.col("label").isNotNull()).cache()
    n, t_read = timed(df.count)  # forces the read (and the cache fill)

    train = df.filter(F.col("flight_date") <= TRAIN_END)
    test = df.filter(F.col("flight_date") > TRAIN_END)
    pos = train.agg(F.avg("label")).first()[0]
    train = train.withColumn("w", F.when(F.col("label") == 1, 1 - pos).otherwise(pos))

    stages = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in CAT]
    stages += [OneHotEncoder(inputCols=[c + "_idx" for c in CAT], outputCols=[c + "_ohe" for c in CAT],
                             handleInvalid="keep"),
               VectorAssembler(inputCols=[c + "_ohe" for c in CAT] + NUM, outputCol="features"),
               LogisticRegression(labelCol="label", weightCol="w", maxIter=30)]
    model, t_fit = timed(lambda: Pipeline(stages=stages).fit(train))
    auc, t_eval = timed(lambda: BinaryClassificationEvaluator(labelCol="label").evaluate(model.transform(test)))
    df.unpersist()
    return {"rows": n, "read_s": t_read, "fit_s": t_fit, "eval_s": t_eval,
            "total_s": time.perf_counter() - t_all, "auc": auc}


# the first run pays one-off JVM and file-cache costs, so it is recorded as a warm-up and not averaged
warmup = one_run()
print(f"warm-up: total={warmup['total_s']:.1f}s (not recorded)")

fields = ["label", "cores", "shuffle_partitions", "repartition", "format", "replicate", "run",
          "rows", "read_s", "fit_s", "eval_s", "total_s", "auc"]
new_file = not os.path.exists(args.results)
with open(args.results, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    if new_file:
        w.writeheader()
    for i in range(1, args.repeat + 1):
        r = one_run()
        row = {"label": args.label, "cores": args.cores, "shuffle_partitions": args.shuffle_partitions,
               "repartition": args.repartition, "format": args.format, "replicate": args.replicate,
               "run": i, **{k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}}
        w.writerow(row)
        f.flush()
        print(f"run {i}: rows={r['rows']:,} read={r['read_s']:.1f}s fit={r['fit_s']:.1f}s "
              f"total={r['total_s']:.1f}s auc={r['auc']:.3f}")
