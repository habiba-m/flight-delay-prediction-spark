"""Flight-only vs flight+weather models on the joined BTS + ASOS Parquet.

Usage:
  python weather_model.py path/to/flights_with_weather.parquet [--covered-only] [--skip-gbt]
                          [--sample 0.1] [--metrics-out metrics.csv]

Both feature sets are trained and tested on the same flights, so the comparison is fair.
Train: Nov 1-23, test: Nov 24-30 (time-based split).

Missing weather is handled in three steps (see fill_weather below):
  1. use the latest earlier report at the same airport, up to FILL_HOURS before the missing hour
  2. otherwise fill numeric fields with the training-set median (Imputer, fit on train only)
  3. record which of these happened in the weather_source feature
"""
import argparse
import csv

from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import Imputer, OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, Window, functions as F

FILL_HOURS = 3
TRAIN_END = "2018-11-23"

BASE_CAT = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]
BASE_NUM = ["dep_hour_local", "DAY_OF_WEEK", "DISTANCE", "CRS_ELAPSED_TIME"]
WEATHER_NUM = ["tmpf", "dwpf", "sknt", "gust", "vsby", "alti", "p01i"]
WEATHER_FLAGS = ["trace_precip", "ifr_or_worse", "precip", "thunder", "winter_wx"]
WEATHER_ALL = WEATHER_NUM + WEATHER_FLAGS + ["flight_cat"]
WEATHER_CAT = ["flight_cat", "weather_source"]

parser = argparse.ArgumentParser()
parser.add_argument("path", help="flights_with_weather Parquet from the join notebook")
parser.add_argument("--covered-only", action="store_true",
                    help="keep only flights from origins that have weather data")
parser.add_argument("--skip-gbt", action="store_true", help="logistic regression only (faster)")
parser.add_argument("--sample", type=float, default=1.0, help="fraction of flights, for a quick test")
parser.add_argument("--metrics-out", help="write the results table to this CSV")
args = parser.parse_args()

spark = (SparkSession.builder
         .appName("weather-model")
         .config("spark.driver.memory", "16g")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
spark.conf.set("spark.sql.session.timeZone", "UTC")

data = spark.read.parquet(args.path)
required = {"flight_date", "ORIGIN", "DEST", "OP_UNIQUE_CARRIER", "dep_hour_local", "DAY_OF_WEEK",
            "DISTANCE", "CRS_ELAPSED_TIME", "label", "weather_hour_utc", "weather_matched",
            *WEATHER_ALL}
missing_cols = required - set(data.columns)
if missing_cols:
    raise ValueError(f"Missing columns in {args.path}: {sorted(missing_cols)}")
if args.sample < 1:
    data = data.sample(withReplacement=False, fraction=args.sample, seed=7)

if args.covered_only:
    # origins that have weather for at least one flight
    covered = data.where("weather_matched").select("ORIGIN").distinct()
    data = data.join(F.broadcast(covered), "ORIGIN", "left_semi")


def fill_weather(frame):
    """Forward-fill from earlier reports, then tag each flight's weather source.

    The frame holds the previous-hour report for each flight (or nulls). For a flight with nothing,
    take the latest non-null value from earlier hours at the same origin (up to FILL_HOURS before
    its weather hour). Only earlier reports are used, so nothing from the future leaks in. The
    earlier reports come from other flights' rows, so hours with no flights are not available.
    """
    hour_seconds = F.col("weather_hour_utc").cast("long")
    earlier = (Window.partitionBy("ORIGIN").orderBy(hour_seconds)
               .rangeBetween(-FILL_HOURS * 3600, -1))
    other_cols = [c for c in frame.columns if c not in WEATHER_ALL]
    filled = frame.select(
        *other_cols,
        *[F.coalesce(F.col(c), F.last(F.col(c), ignorenulls=True).over(earlier)).alias(c)
          for c in WEATHER_ALL],
    )
    filled = (filled
              # tmpf is almost never null in a real report, so it shows whether any report was found
              .withColumn("weather_source",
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


data = fill_weather(data)

train = data.filter(F.col("flight_date") <= TRAIN_END)
test = data.filter(F.col("flight_date") > TRAIN_END)

# class weights to handle the 82/18 imbalance
pos_rate = train.agg(F.avg("label")).collect()[0][0]
train = train.withColumn("w", F.when(F.col("label") == 1, 1 - pos_rate).otherwise(pos_rate))
train.cache()
test.cache()
print(f"flights: train={train.count():,}, test={test.count():,}"
      f"{' (covered origins only)' if args.covered_only else ''}")
print("weather source in test flights:")
test.groupBy("weather_source").count().orderBy(F.desc("count")).show()


def make_pipeline(classifier, cat_cols, num_cols, impute_cols=()):
    indexers = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in cat_cols]
    encoder = OneHotEncoder(inputCols=[c + "_idx" for c in cat_cols],
                            outputCols=[c + "_ohe" for c in cat_cols], handleInvalid="keep")
    stages = indexers + [encoder]
    if impute_cols:
        # median fit on the training data only (the pipeline is fit on train)
        stages.append(Imputer(inputCols=list(impute_cols),
                              outputCols=[c + "_imp" for c in impute_cols], strategy="median"))
    numeric = [c + "_imp" if c in impute_cols else c for c in num_cols]
    stages.append(VectorAssembler(inputCols=[c + "_ohe" for c in cat_cols] + numeric,
                                  outputCol="features"))
    return Pipeline(stages=stages + [classifier])


def evaluate(model, frame, features, name, threshold=0.5):
    pred = model.transform(frame).withColumn("p1", vector_to_array(F.col("probability"))[1])
    roc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC").evaluate(pred)
    pr = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderPR").evaluate(pred)
    c = (pred.withColumn("yhat", (F.col("p1") >= threshold).cast("int"))
         .agg(F.sum(((F.col("yhat") == 1) & (F.col("label") == 1)).cast("int")).alias("tp"),
              F.sum(((F.col("yhat") == 1) & (F.col("label") == 0)).cast("int")).alias("fp"),
              F.sum(((F.col("yhat") == 0) & (F.col("label") == 1)).cast("int")).alias("fn"),
              F.sum(((F.col("yhat") == 0) & (F.col("label") == 0)).cast("int")).alias("tn"))
         .collect()[0])
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = (tp + tn) / (tp + fp + fn + tn)
    print(f"{features:15s} {name:20s} acc={acc:.3f} prec={prec:.3f} rec={rec:.3f} "
          f"f1={f1:.3f} ROC-AUC={roc:.3f} PR-AUC={pr:.3f}")
    return {"features": features, "model": name, "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1, "roc_auc": roc, "pr_auc": pr}


base = test.agg(F.avg("label")).collect()[0][0]
print(f"majority-class baseline: accuracy={1 - base:.3f}, ROC-AUC=0.500")

classifiers = [("logistic regression",
                lambda: LogisticRegression(labelCol="label", featuresCol="features", weightCol="w", maxIter=30))]
if not args.skip_gbt:
    classifiers.append(("GBT",
                        lambda: GBTClassifier(labelCol="label", featuresCol="features", weightCol="w",
                                              maxIter=20, maxDepth=5, maxBins=400)))

feature_sets = [
    ("flight-only", BASE_CAT, BASE_NUM, ()),
    ("flight+weather", BASE_CAT + WEATHER_CAT, BASE_NUM + WEATHER_NUM + WEATHER_FLAGS, WEATHER_NUM),
]
results = []
for features, cats, nums, impute in feature_sets:
    for name, new_classifier in classifiers:
        model = make_pipeline(new_classifier(), cats, nums, impute).fit(train)
        results.append(evaluate(model, test, features, name))

if args.metrics_out:
    with open(args.metrics_out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"wrote {args.metrics_out}")
