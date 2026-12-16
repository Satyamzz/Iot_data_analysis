import logging
import os
import shutil
import sys
pyrefly: ignore[missing-import]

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
        if os.path.exists(model_path):
            logger.warning("Found existing model directory at %s; removing.", model_path)
            shutil.rmtree(model_path)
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
            .config("spark.driver.memory", "4g")
            .config("spark.executor.memory", "4g")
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
    training_data = assembler.transform(df).select("features", "label")
    train_data, test_data = training_data.randomSplit([0.8, 0.2], seed=42)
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

    logger.info(
        "Held-out evaluation - Train records: %d | Test records: %d | Accuracy: %.2f%% | Weighted precision: %.2f%% | Weighted recall: %.2f%%",
        train_count,
        test_count,
        accuracy * 100,
        precision * 100,
        recall * 100,
    )

    spark.stop()


if __name__ == "__main__":
    main()
