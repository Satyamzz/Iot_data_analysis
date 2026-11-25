import logging
import sys
import time
import traceback
import warnings

import findspark
from elasticsearch import Elasticsearch, helpers
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import FloatType, LongType, StringType, StructField, StructType, TimestampType

findspark.init("/opt/spark")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

logger.info("Initializing Elasticsearch stream pipeline.")
warnings.filterwarnings("ignore")
checkpointDir = "file:///tmp/streaming/kafka_office_input"

# Initialize Spark Session
try:
    logger.info("Creating Spark session.")
    spark = (
        SparkSession.builder.appName("Streaming Kafka-Spark")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.executor.memory", "2g")
        .config("spark.sql.shuffle.partitions", "10")
        .config("spark.default.parallelism", "10")
        .config("spark.network.timeout", "800s")
        .config("spark.executor.heartbeatInterval", "60s")
        .config("spark.storage.blockManagerSlaveTimeoutMs", "800s")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.4.1")
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")
    logger.info("Spark session created successfully.")
except Exception as e:
    logger.error("Spark session error: %s", str(e))
    traceback.print_exc()
    sys.exit(1)

# Kafka data read configuration
try:
    logger.info("Establishing Kafka connection.")
    kafka_df = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", "kafka:9092")
        .option("subscribe", "office-input")
        .option("startingOffsets", "earliest")
        .option("failOnDataLoss", "false")
        .option("maxOffsetsPerTrigger", 1000)
        .load()
    )
    logger.info("Kafka connection successful.")
except Exception as e:
    logger.error("Kafka connection error: %s", str(e))
    sys.exit(1)

# Elasticsearch connection and index configuration
try:
    logger.info("Establishing Elasticsearch connection.")
    es = Elasticsearch(
        ["http://es:9200"],
        verify_certs=False,
        timeout=30,
        retry_on_timeout=True,
        max_retries=3,
    )

    # Check and delete old index
    if es.indices.exists(index="office_input"):
        logger.warning("Found existing index 'office_input'; deleting.")
        es.indices.delete(index="office_input")
        time.sleep(2)

    # New index mapping
    index_mapping = {
        "mappings": {
            "properties": {
                "event_ts_min": {"type": "date"},
                "co2": {"type": "float"},
                "humidity": {"type": "float"},
                "light": {"type": "float"},
                "temperature": {"type": "float"},
                "room": {"type": "keyword"},
                "pir": {"type": "float"},
                "if_movement": {"type": "keyword"},
            }
        },
        "settings": {
            "number_of_shards": 2,
            "number_of_replicas": 0,
            "refresh_interval": "1s",
        },
    }

    es.indices.create(index="office_input", body=index_mapping)
    logger.info("Elasticsearch index 'office_input' created successfully.")

except Exception as e:
    logger.error("Elasticsearch configuration error: %s", str(e))
    sys.exit(1)

# Data transformations
logger.info("Starting data processing pipeline.")

# Parse JSON data
df2 = kafka_df.selectExpr("CAST(value AS STRING)")

# Define sensor schema
schema = StructType(
    [
        StructField("event_ts_min", TimestampType(), True),
        StructField("ts_min_bignt", LongType(), True),
        StructField("room", StringType(), True),
        StructField("co2", FloatType(), True),
        StructField("light", FloatType(), True),
        StructField("temp", FloatType(), True),
        StructField("humidity", FloatType(), True),
        StructField("pir", FloatType(), True),
    ]
)

# Extract and configure data from JSON
df3 = df2.select(F.from_json(F.col("value"), schema).alias("data")).select("data.*")
df4 = df3.withColumn(
    "if_movement", F.when(F.col("pir") > 0.0, "movement").otherwise("no_movement")
)


def process_batch(batch_df, batch_id):
    """Write each micro-batch to Elasticsearch."""
    batch_start_time = time.time()
    retry_count = 3

    while retry_count > 0:
        try:
            logger.info("Processing batch %d.", batch_id)

            rows = batch_df.collect()
            bulk_data = []
            chunk_size = 500
            total_rows = len(rows)
            processed_rows = 0

            for row in rows:
                try:
                    # Create Elasticsearch document for each record
                    doc = {
                        "event_ts_min": row.event_ts_min,
                        "co2": float(row.co2) if row.co2 is not None else 0.0,
                        "humidity": float(row.humidity) if row.humidity is not None else 0.0,
                        "light": float(row.light) if row.light is not None else 0.0,
                        "temperature": float(row.temp) if row.temp is not None else 0.0,
                        "room": row.room,
                        "pir": float(row.pir) if row.pir is not None else 0.0,
                        "if_movement": row.if_movement,
                    }

                    bulk_data.append({"_index": "office_input", "_source": doc})

                    processed_rows += 1
                    # Bulk write when chunk size is reached
                    if len(bulk_data) >= chunk_size:
                        success, failed = helpers.bulk(es, bulk_data, stats_only=True)
                        logger.info("Chunk written (%d/%d).", processed_rows, total_rows)
                        bulk_data = []

                except Exception as row_error:
                    logger.warning("Row processing error: %s", str(row_error))
                    continue

            # Process remaining data
            if bulk_data:
                success, failed = helpers.bulk(es, bulk_data, stats_only=True)
                logger.info("Final chunk written (total: %d).", total_rows)

            batch_duration = time.time() - batch_start_time
            logger.info(
                "Batch %d complete - Records: %d | Duration: %.2fs",
                batch_id,
                total_rows,
                batch_duration,
            )
            break

        except Exception as e:
            retry_count -= 1
            if retry_count == 0:
                logger.error("Maximum retry count reached: %s", str(e))
                raise e
            logger.warning("Retrying batch %d (remaining attempts: %d).", batch_id, retry_count)
            time.sleep(5)


# Start streaming process
try:
    query = (
        df4.writeStream.foreachBatch(process_batch)
        .option("checkpointLocation", checkpointDir)
        .trigger(processingTime="5 seconds")
        .start()
    )

    logger.info(
        "Stream started: Kafka (office-input) -> Elasticsearch (office_input) | Trigger: 5s | Checkpoint: %s",
        checkpointDir,
    )

    query.awaitTermination()

except Exception as e:
    logger.error("Stream startup error: %s", str(e))
    sys.exit(1)

logger.info("Process completed.")
