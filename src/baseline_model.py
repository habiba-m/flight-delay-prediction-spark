from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import LogisticRegression, GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array

import sys
from pyspark.sql import SparkSession, functions as F

spark = (SparkSession.builder
         .appName("baseline-model")
         .config("spark.driver.memory", "16g")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

path = sys.argv[1]

raw = spark.read.csv(path, header=True, inferSchema=True)

flights = (raw.select(
        F.col("DayOfWeek").alias("DAY_OF_WEEK"),
        F.to_date(F.col("FlightDate").cast("string")).alias("flight_date"),
        F.col("Reporting_Airline").alias("OP_UNIQUE_CARRIER"),
        F.col("Origin").alias("ORIGIN"),
        F.col("Dest").alias("DEST"),
        F.col("CRSDepTime").alias("CRS_DEP_TIME"),
        F.col("DepDel15").alias("DEP_DEL15"),
        F.col("Cancelled").alias("CANCELLED"),
        F.col("Diverted").alias("DIVERTED"),
        F.col("CRSElapsedTime").alias("CRS_ELAPSED_TIME"),
        F.col("Distance").alias("DISTANCE"))
    .filter((F.col("CANCELLED") == 0) & (F.col("DIVERTED") == 0))
    .withColumn("dep_hour_local", (F.col("CRS_DEP_TIME") / 100).cast("int") % 24)
    .withColumn("label", F.col("DEP_DEL15").cast("int")))

cat_cols = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]
num_cols = ["dep_hour_local", "DAY_OF_WEEK", "DISTANCE", "CRS_ELAPSED_TIME"]

# time-based split: train on Nov 1-23, test on Nov 24-30
train = flights.filter(F.col("flight_date") <= "2018-11-23")
test  = flights.filter(F.col("flight_date") >  "2018-11-23")

# class weights to handle the 82/18 imbalance
pos_rate = train.agg(F.avg("label")).collect()[0][0]
train = train.withColumn("w", F.when(F.col("label") == 1, 1 - pos_rate).otherwise(pos_rate))

def make_pipeline(classifier):
    idx = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in cat_cols]
    ohe = OneHotEncoder(inputCols=[c + "_idx" for c in cat_cols],
                        outputCols=[c + "_ohe" for c in cat_cols], handleInvalid="keep")
    asm = VectorAssembler(inputCols=[c + "_ohe" for c in cat_cols] + num_cols, outputCol="features")
    return Pipeline(stages=idx + [ohe, asm, classifier])

def evaluate(model, data, name, threshold=0.5):
    pred = model.transform(data).withColumn("p1", vector_to_array(F.col("probability"))[1])
    roc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC").evaluate(pred)
    pr  = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderPR").evaluate(pred)
    c = (pred.withColumn("yhat", (F.col("p1") >= threshold).cast("int"))
         .agg(F.sum(((F.col("yhat")==1)&(F.col("label")==1)).cast("int")).alias("tp"),
              F.sum(((F.col("yhat")==1)&(F.col("label")==0)).cast("int")).alias("fp"),
              F.sum(((F.col("yhat")==0)&(F.col("label")==1)).cast("int")).alias("fn"),
              F.sum(((F.col("yhat")==0)&(F.col("label")==0)).cast("int")).alias("tn"))
         .collect()[0])
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    prec = tp/(tp+fp) if tp+fp else 0.0
    rec  = tp/(tp+fn) if tp+fn else 0.0
    f1   = 2*prec*rec/(prec+rec) if prec+rec else 0.0
    print(f"{name:22s} acc={(tp+tn)/(tp+fp+fn+tn):.3f} prec={prec:.3f} rec={rec:.3f} f1={f1:.3f} ROC-AUC={roc:.3f} PR-AUC={pr:.3f}")

base = test.agg(F.avg("label")).collect()[0][0]
print(f"majority-class baseline: accuracy={1-base:.3f}, ROC-AUC=0.500")

lr  = make_pipeline(LogisticRegression(labelCol="label", featuresCol="features", weightCol="w", maxIter=30)).fit(train)
evaluate(lr, test, "logistic regression")
gbt = make_pipeline(GBTClassifier(labelCol="label", featuresCol="features", weightCol="w",
                                  maxIter=20, maxDepth=5, maxBins=400)).fit(train)
evaluate(gbt, test, "GBT")