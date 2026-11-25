import logging
import time

from elasticsearch import Elasticsearch
from pyspark.sql import SparkSession

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

logger.info("Starting connection tests.")

# 1. Create Spark Session
try:
    logger.info("Creating Spark session.")
    spark = (
        SparkSession.builder.appName("Connection Test")
        .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.4.1")
        .config("spark.sql.streaming.checkpointLocation", "/tmp/checkpoint")
        .getOrCreate()
    )
    logger.info("Spark session created successfully.")
except Exception as e:
    logger.error("Spark session creation error: %s", e)

# 2. Test Kafka Connection
try:
    logger.info("Testing Kafka connection (topic: test-topic).")
    df = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", "kafka:9092")
        .option("subscribe", "test-topic")
        .load()
    )
    logger.info("Kafka connection successful; topic is accessible.")

    # Try starting a simple stream
    query = df.writeStream.format("console").outputMode("append").start()

    logger.info("Kafka stream started; monitoring for 5 seconds.")
    time.sleep(5)
    query.stop()
    logger.info("Kafka stream stopped.")

except Exception as e:
    logger.error("Kafka connection error: %s", e)

# 3. Test Elasticsearch Connection
try:
    logger.info("Testing Elasticsearch connection.")
    es = Elasticsearch(["http://es:9200"])
    if es.ping():
        logger.info("Elasticsearch connection successful; service is responding.")
        cluster_info = es.info()
        logger.info("Elasticsearch version: %s", cluster_info["version"]["number"])
    else:
        logger.warning("Elasticsearch is not responding.")
except Exception as e:
    logger.error("Elasticsearch connection error: %s", e)

logger.info("All connection tests completed.")
