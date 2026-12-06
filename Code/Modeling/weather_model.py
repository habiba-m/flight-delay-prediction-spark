"""Flight-only vs flight+weather models on the joined BTS + ASOS Parquet.

Based on Habiba's weather_model.py at f8051e9.

Usage:
  python weather_model.py path/to/flights_with_weather.parquet [--covered-only] [--skip-gbt]
                          [--sample 0.1] [--metrics-out metrics.csv]
                          [--gbt-trees 20] [--gbt-depth 5] [--inbound inbound_features.parquet]
                          [--random-forest | --random-forest-only | --tune-rf]
                          [--rf-validation-out validation.csv]

Feature sets are cumulative and all trained and tested on the same flights, so the comparison is fair:
  flight-only  ->  + weather  ->  + congestion  ->  + inbound aircraft (only with --inbound)
Train: Nov 1-23, test: Nov 24-30 (time-based split).

Congestion = number of scheduled departures at the origin in the flight's hour and the hour before.
Inbound aircraft = what is known about the plane's previous flight 2 hours before departure
(from build_inbound_features.py).

Missing weather is handled in three steps (see fill_weather below):
  1. use the latest earlier report at the same airport, up to FILL_HOURS before the missing hour
  2. otherwise fill numeric fields with the training-set median (Imputer, fit on train only)
  3. record which of these happened in the weather_source feature
"""
import argparse
import csv

from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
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
CONGESTION_NUM = ["origin_hour_deps", "origin_prev_hour_deps"]
INBOUND_CAT = ["inbound_status"]
INBOUND_NUM = ["inbound_delay_min", "turnaround_min"]
INBOUND_KEY = ["flight_date", "OP_UNIQUE_CARRIER", "ORIGIN", "DEST", "CRS_DEP_TIME"]
TURNAROUND_CAP = 600  # minutes; a longer gap (or no previous flight) means the aircraft is not a constraint
RF_BASELINE = (60, 10, "0.10")
RF_PARAMETER_GRID = (
    RF_BASELINE,
    (120, 10, "0.10"),
    (60, 12, "0.10"),
    (60, 10, "0.30"),
    (60, 12, "0.30"),
    (60, 14, "0.30"),
)
RF_VALIDATION_WINDOWS = (
    ("2018-11-12", "2018-11-16"),
    ("2018-11-16", "2018-11-20"),
    ("2018-11-20", TRAIN_END),
)

parser = argparse.ArgumentParser()
parser.add_argument("path", help="flights_with_weather Parquet from the join notebook")
parser.add_argument("--covered-only", action="store_true",
                    help="keep only flights from origins that have weather data")
parser.add_argument("--skip-gbt", action="store_true", help="skip gradient-boosted trees")
parser.add_argument("--sample", type=float, default=1.0, help="fraction of flights, for a quick test")
parser.add_argument("--metrics-out", help="write the results table to this CSV")
parser.add_argument("--gbt-trees", type=int, default=20, help="GBT number of trees (maxIter)")
parser.add_argument("--gbt-depth", type=int, default=5, help="GBT maximum tree depth")
parser.add_argument("--inbound", help="Parquet from build_inbound_features.py; adds the inbound-aircraft feature set")
rf_mode = parser.add_mutually_exclusive_group()
rf_mode.add_argument("--random-forest", action="store_true", help="also fit the previously tuned random forest")
rf_mode.add_argument("--random-forest-only", action="store_true", help="fit only the previously tuned random forest")
rf_mode.add_argument("--tune-rf", action="store_true",
                     help="select RF parameters on rolling validation and test with all features")
parser.add_argument("--rf-validation-out", help="write the per-fold RF tuning results to this CSV")
args = parser.parse_args()
if args.tune_rf and not args.inbound:
    parser.error("--tune-rf requires --inbound")
if args.rf_validation_out and not args.tune_rf:
    parser.error("--rf-validation-out requires --tune-rf")

spark = (SparkSession.builder
         .appName("weather-model")
         .config("spark.driver.memory", "16g")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
spark.conf.set("spark.sql.session.timeZone", "UTC")

data = spark.read.parquet(args.path)
required = {"flight_date", "ORIGIN", "DEST", "OP_UNIQUE_CARRIER", "dep_hour_local", "DAY_OF_WEEK",
            "DISTANCE", "CRS_ELAPSED_TIME", "label", "weather_hour_utc", "weather_matched",
            "sched_dep_utc", "CRS_DEP_TIME",
            *WEATHER_ALL}
missing_cols = required - set(data.columns)
if missing_cols:
    raise ValueError(f"Missing columns in {args.path}: {sorted(missing_cols)}")


def add_congestion(frame):
    """Scheduled departures at the origin in this flight's UTC hour and the hour before.

    Computed from the schedule before any sampling or filtering, so a sample run still sees the true
    counts. It uses no outcomes, only how many flights were scheduled.
    """
    hour = F.date_trunc("hour", "sched_dep_utc")
    per_hour = (frame.withColumn("dep_hour", hour).groupBy("ORIGIN", "dep_hour")
                .agg(F.count("*").alias("origin_hour_deps")))
    prev_hour = (per_hour.withColumn("dep_hour", F.col("dep_hour") + F.expr("INTERVAL 1 HOUR"))
                 .withColumnRenamed("origin_hour_deps", "origin_prev_hour_deps"))
    return (frame.withColumn("dep_hour", hour)
            .join(per_hour, ["ORIGIN", "dep_hour"], "left")
            .join(prev_hour, ["ORIGIN", "dep_hour"], "left")
            .withColumn("origin_prev_hour_deps", F.coalesce("origin_prev_hour_deps", F.lit(0)))
            .drop("dep_hour"))


def add_inbound(frame, path):
    inbound = spark.read.parquet(path)
    absent = set(INBOUND_KEY + ["inbound_status", "inbound_delay_min", "turnaround_min"]) - set(inbound.columns)
    if absent:
        raise ValueError(f"Missing columns in {path}: {sorted(absent)}")
    joined = frame.join(inbound, INBOUND_KEY, "left")
    return (joined
            # flights not in the inbound file (no tail number, ambiguous key) get their own category
            .withColumn("inbound_status", F.coalesce("inbound_status", F.lit("unknown")))
            .withColumn("inbound_delay_min", F.coalesce(F.col("inbound_delay_min"), F.lit(0.0)))
            .withColumn("turnaround_min", F.least(F.coalesce(F.col("turnaround_min"), F.lit(float(TURNAROUND_CAP))),
                                                  F.lit(float(TURNAROUND_CAP)))))


n_input = data.count()
data = add_congestion(data)
if args.inbound:
    data = add_inbound(data, args.inbound)
if data.count() != n_input:
    raise ValueError("Joining the extra features changed the number of flights; check for duplicate keys.")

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

def with_training_weights(frame):
    """Estimate class weights from the fitting period only."""
    pos_rate = frame.agg(F.avg("label")).first()[0]
    if pos_rate is None or not 0 < pos_rate < 1:
        raise ValueError("The fitting period must contain both label classes.")
    return frame.withColumn("w", F.when(F.col("label") == 1, 1 - pos_rate).otherwise(pos_rate))


train = with_training_weights(train)
train.cache()
test.cache()
print(f"flights: train={train.count():,}, test={test.count():,}"
      f"{' (covered origins only)' if args.covered_only else ''}")
print("weather source in test flights:")
test.groupBy("weather_source").count().orderBy(F.desc("count")).show()


def feature_stages(cat_cols, num_cols, impute_cols):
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
    return stages


def make_pipeline(classifier, cat_cols, num_cols, impute_cols):
    return Pipeline(stages=feature_stages(cat_cols, num_cols, impute_cols) + [classifier])


def random_forest(num_trees, max_depth, feature_subset):
    return RandomForestClassifier(labelCol="label", featuresCol="features", weightCol="w",
                                  numTrees=num_trees, maxDepth=max_depth,
                                  featureSubsetStrategy=feature_subset, seed=7)


def write_metrics(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tune_random_forest(frame, cats, nums, impute):
    """Use expanding training windows and select by mean validation PR-AUC."""
    evaluator = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderPR")
    validation_rows = []
    scores = {params: [] for params in RF_PARAMETER_GRID}
    for fit_end, validation_end in RF_VALIDATION_WINDOWS:
        fit = with_training_weights(frame.where(F.col("flight_date") <= fit_end))
        validation = frame.where((F.col("flight_date") > fit_end)
                                 & (F.col("flight_date") <= validation_end))
        preprocessing = Pipeline(stages=feature_stages(cats, nums, impute)).fit(fit)
        fit_vectors = preprocessing.transform(fit).select("label", "w", "features").cache()
        valid_vectors = preprocessing.transform(validation).select("label", "features").cache()
        try:
            fit_count, validation_count = fit_vectors.count(), valid_vectors.count()
            print(f"RF validation: fit through {fit_end} ({fit_count:,}), "
                  f"validate through {validation_end} ({validation_count:,})")
            for params in RF_PARAMETER_GRID:
                trees, depth, subset = params
                model = random_forest(*params).fit(fit_vectors)
                pr_auc = evaluator.evaluate(model.transform(valid_vectors))
                scores[params].append(pr_auc)
                validation_rows.append({
                    "fit_end": fit_end, "validation_end": validation_end,
                    "fit_rows": fit_count, "validation_rows": validation_count,
                    "num_trees": trees, "max_depth": depth, "feature_subset": subset,
                    "pr_auc": pr_auc,
                })
                print(f"  trees={trees} depth={depth} subset={subset} PR-AUC={pr_auc:.6f}")
        finally:
            fit_vectors.unpersist()
            valid_vectors.unpersist()
        if args.rf_validation_out:
            write_metrics(args.rf_validation_out, validation_rows)
    means = {params: sum(values) / len(values) for params, values in scores.items()}
    selected = max(means, key=means.get)
    print(f"RF selected {selected}, mean validation PR-AUC={means[selected]:.6f} "
          f"(baseline {means[RF_BASELINE]:.6f})")
    return selected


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
    print(f"{features:18s} {name:20s} acc={acc:.3f} prec={prec:.3f} rec={rec:.3f} "
          f"f1={f1:.3f} ROC-AUC={roc:.3f} PR-AUC={pr:.3f}")
    return {"features": features, "model": name, "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1, "roc_auc": roc, "pr_auc": pr,
            "threshold": threshold, "tn": tn, "fp": fp, "fn": fn, "tp": tp}


base = test.agg(F.avg("label")).collect()[0][0]
print(f"majority-class baseline: accuracy={1 - base:.3f}, ROC-AUC=0.500")

classifiers = []
if not (args.random_forest_only or args.tune_rf):
    classifiers.append(("logistic regression",
                        lambda: LogisticRegression(labelCol="label", featuresCol="features", weightCol="w",
                                                   maxIter=30)))
if not (args.skip_gbt or args.random_forest_only or args.tune_rf):
    classifiers.append(("GBT",
                        lambda: GBTClassifier(labelCol="label", featuresCol="features", weightCol="w",
                                              maxIter=args.gbt_trees, maxDepth=args.gbt_depth,
                                              maxBins=400)))
if args.random_forest or args.random_forest_only:
    classifiers.append(("random forest", lambda: random_forest(*RF_BASELINE)))
    print("Random Forest settings: 60 trees, max depth 10, feature subset 0.10, seed 7")

feature_sets = [
    ("flight-only", BASE_CAT, BASE_NUM, ()),
    ("+weather", BASE_CAT + WEATHER_CAT, BASE_NUM + WEATHER_NUM + WEATHER_FLAGS, WEATHER_NUM),
    ("+congestion", BASE_CAT + WEATHER_CAT, BASE_NUM + WEATHER_NUM + WEATHER_FLAGS + CONGESTION_NUM, WEATHER_NUM),
]
if args.inbound:
    feature_sets.append(("+inbound aircraft", BASE_CAT + WEATHER_CAT + INBOUND_CAT,
                         BASE_NUM + WEATHER_NUM + WEATHER_FLAGS + CONGESTION_NUM + INBOUND_NUM, WEATHER_NUM))
    print("inbound status in test flights:")
    test.groupBy("inbound_status").count().orderBy(F.desc("count")).show()
results = []
if args.tune_rf:
    features, cats, nums, impute = feature_sets[-1]
    params = tune_random_forest(train, cats, nums, impute)
    model = make_pipeline(random_forest(*params), cats, nums, impute).fit(train)
    result = evaluate(model, test, features, "random forest")
    result.update(zip(("num_trees", "max_depth", "feature_subset"), params))
    results.append(result)
else:
    for features, cats, nums, impute in feature_sets:
        for name, new_classifier in classifiers:
            model = make_pipeline(new_classifier(), cats, nums, impute).fit(train)
            results.append(evaluate(model, test, features, name))

if args.metrics_out:
    write_metrics(args.metrics_out, results)
    print(f"wrote {args.metrics_out}")
