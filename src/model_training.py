import csv
import logging
import os
import sys
from datetime import datetime, timezone
# pyrefly: ignore[missing-import]

import findspark
import pyspark.sql.functions as F
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql.types import FloatType, IntegerType, StringType, StructField, StructType

findspark.init("/opt/spark")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def setup_model_directory(model_path: str) -> bool:
    """Prepare the output directory for the trained model."""
    try:
        os.makedirs(model_path, exist_ok=True)
        logger.info("Prepared model directory: %s", model_path)
        return True
    except Exception as exc:
        logger.error("Failed to prepare model directory: %s", exc)
        return False


def main() -> None:
    logger.info("Starting ML model training pipeline.")

    model_path = "/opt/spark/ml_model"
    data_path = "/opt/data-generator/input/sensors.csv"

    if not setup_model_directory(model_path):
        sys.exit(1)

    try:
        spark = (
            SparkSession.builder.appName("ML Model Training")
            .master("local[2]")
            .config("spark.driver.memory", "1g")
            .config("spark.executor.memory", "1g")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("ERROR")
        logger.info("Spark session initialized.")
    except Exception as exc:
        logger.error("Failed to create Spark session: %s", exc)
        sys.exit(1)

    schema = StructType(
        [
            StructField("event_ts_min", StringType(), True),
            StructField("ts_min_bignt", IntegerType(), True),
            StructField("room", StringType(), True),
            StructField("co2", FloatType(), True),
            StructField("light", FloatType(), True),
            StructField("temp", FloatType(), True),
            StructField("humidity", FloatType(), True),
            StructField("pir", FloatType(), True),
        ]
    )

    try:
        logger.info("Reading training data from %s", data_path)
        df = spark.read.csv(data_path, schema=schema, header=True)
        total_records = df.count()
        logger.info("Loaded %d records.", total_records)
    except Exception as exc:
        logger.error("Failed to read training data: %s", exc)
        spark.stop()
        sys.exit(1)

    logger.info("Preparing feature vectors.")
    df = df.withColumn("label", F.when(F.col("pir") > 0, 1.0).otherwise(0.0))
    assembler = VectorAssembler(
        inputCols=["co2", "light", "temp", "humidity"],
        outputCol="features",
    )
    training_data = assembler.transform(df).select("ts_min_bignt", "features", "label")
    cutoff_timestamp = df.approxQuantile("ts_min_bignt", [0.8], 0.001)[0]
    train_data = training_data.filter(F.col("ts_min_bignt") <= cutoff_timestamp).select(
        "features", "label"
    )
    test_data = training_data.filter(F.col("ts_min_bignt") > cutoff_timestamp).select(
        "features", "label"
    )
    train_count = train_data.count()
    test_count = test_data.count()
    if train_count == 0 or test_count == 0:
        logger.error("Not enough records for an 80/20 train/test split.")
        spark.stop()
        sys.exit(1)

    logger.info("Training LogisticRegression model (maxIter=10).")
    try:
        lr = LogisticRegression(
            featuresCol="features",
            labelCol="label",
            maxIter=10,
        )
        model = lr.fit(train_data)
        model.write().overwrite().save(model_path)
        logger.info("Model saved to %s", model_path)
    except Exception as exc:
        logger.error("Model training failed: %s", exc)
        spark.stop()
        sys.exit(1)

    logger.info("Evaluating model on held-out test data.")
    predictions = model.transform(test_data)
    accuracy = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="accuracy"
    ).evaluate(predictions)
    precision = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="weightedPrecision"
    ).evaluate(predictions)
    recall = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="weightedRecall"
    ).evaluate(predictions)
    confusion = predictions.agg(
        F.sum(F.when((F.col("label") == 1) & (F.col("prediction") == 1), 1).otherwise(0)).alias("tp"),
        F.sum(F.when((F.col("label") == 0) & (F.col("prediction") == 1), 1).otherwise(0)).alias("fp"),
        F.sum(F.when((F.col("label") == 0) & (F.col("prediction") == 0), 1).otherwise(0)).alias("tn"),
        F.sum(F.when((F.col("label") == 1) & (F.col("prediction") == 0), 1).otherwise(0)).alias("fn"),
    ).first()
    true_positive, false_positive, true_negative, false_negative = (
        int(confusion[name] or 0) for name in ("tp", "fp", "tn", "fn")
    )
    positive_precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    positive_recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    positive_f1 = (
        2 * positive_precision * positive_recall / (positive_precision + positive_recall)
        if positive_precision + positive_recall
        else 0.0
    )
    majority_baseline_accuracy = max(true_positive + false_negative, true_negative + false_positive) / test_count
    test_movement_records = true_positive + false_negative

    logger.info(
        "Chronological holdout - Train records: %d | Test records: %d | Accuracy: %.2f%% | Weighted precision: %.2f%% | Weighted recall: %.2f%% | Movement precision: %.2f%% | Movement recall: %.2f%% | Majority baseline: %.2f%%",
        train_count,
        test_count,
        accuracy * 100,
        precision * 100,
        recall * 100,
        positive_precision * 100,
        positive_recall * 100,
        majority_baseline_accuracy * 100,
    )

    results_path = "/app/analysis/model_evaluation.csv"
    try:
        os.makedirs(os.path.dirname(results_path), exist_ok=True)
        fieldnames = [
            "evaluated_at_utc",
            "split_type",
            "cutoff_timestamp",
            "train_records",
            "test_records",
            "test_movement_records",
            "accuracy",
            "weighted_precision",
            "weighted_recall",
            "movement_precision",
            "movement_recall",
            "movement_f1",
            "majority_baseline_accuracy",
        ]
        existing_rows = []
        if os.path.exists(results_path):
            with open(results_path, newline="", encoding="utf-8") as existing_file:
                existing_rows = list(csv.DictReader(existing_file))
        with open(results_path, "w", newline="", encoding="utf-8") as results_file:
            writer = csv.DictWriter(results_file, fieldnames=fieldnames)
            writer.writeheader()
            for row in existing_rows:
                writer.writerow({key: row.get(key, "") for key in fieldnames})
            writer.writerow(
                {
                    "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "split_type": "chronological",
                    "cutoff_timestamp": int(cutoff_timestamp),
                    "train_records": train_count,
                    "test_records": test_count,
                    "test_movement_records": test_movement_records,
                    "accuracy": accuracy,
                    "weighted_precision": precision,
                    "weighted_recall": recall,
                    "movement_precision": positive_precision,
                    "movement_recall": positive_recall,
                    "movement_f1": positive_f1,
                    "majority_baseline_accuracy": majority_baseline_accuracy,
                }
            )
        logger.info("Evaluation metrics appended to %s", results_path)
    except Exception as exc:
        logger.warning("Could not save evaluation metrics to CSV: %s", exc)

    spark.stop()


if __name__ == "__main__":
    main()
