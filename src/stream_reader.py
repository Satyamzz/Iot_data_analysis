import logging
import os
import time

import findspark
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import LongType, StringType, StructField, StructType

findspark.init("/opt/spark")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

logging.getLogger("org.apache.spark").setLevel(logging.ERROR)
logging.getLogger("org.apache.kafka").setLevel(logging.ERROR)


def save_to_csv(df, is_first_room=False):
    try:
        pandas_df = df.toPandas()

        mode = "w" if is_first_room else "a"
        header = is_first_room
        pandas_df.to_csv(
            "/opt/data-generator/input/sensors.csv",
            mode=mode,
            header=header,
            index=False,
        )
        return True
    except Exception as e:
        logger.error("CSV save error: %s", str(e))
        return False


def process_room_data(spark, room_name, directory_path, save_training=False, is_first_room=False):
    try:
        logger.info("Starting process for Room %s.", room_name)

        sensor_files = {
            "co2": "co2.csv",
            "humidity": "humidity.csv",
            "light": "light.csv",
            "pir": "pir.csv",
            "temperature": "temperature.csv",
        }

        schema = StructType(
            [
                StructField("ts_min_bignt", StringType(), True),
                StructField("sensor_value", StringType(), True),
            ]
        )

        full_path = os.path.join(directory_path, room_name, "full.csv")
        dataframes = {}
        if os.path.exists(full_path):
            logger.info("[Room %s] Reading joined full.csv.", room_name)
            full_schema = StructType(
                [
                    StructField("timestamp", StringType(), True),
                    StructField("co2", StringType(), True),
                    StructField("humidity", StringType(), True),
                    StructField("light", StringType(), True),
                    StructField("pir", StringType(), True),
                    StructField("temperature", StringType(), True),
                ]
            )
            full = spark.read.option("header", "true").schema(full_schema).csv(full_path)
            df = full.select(
                F.date_format(
                    F.to_timestamp("timestamp", "yyyy-MM-dd HH:mm:ss"),
                    "yyyy-MM-dd HH:mm:ss",
                ).alias("event_ts_min"),
                F.unix_timestamp("timestamp", "yyyy-MM-dd HH:mm:ss").cast(LongType()).alias("ts_min_bignt"),
                F.lit(room_name).alias("room"),
                F.col("co2").cast("double").alias("co2"),
                F.col("light").cast("double").alias("light"),
                F.col("temperature").cast("double").alias("temp"),
                F.col("humidity").cast("double").alias("humidity"),
                F.col("pir").cast("double").alias("pir"),
            ).orderBy("ts_min_bignt")
        else:
            for sensor_type, filename in sensor_files.items():
                file_path = os.path.join(directory_path, room_name, filename)

                if not os.path.exists(file_path):
                    logger.warning("[Room %s] %s not found.", room_name, filename)
                    continue

                logger.info("[Room %s] Reading %s.", room_name, filename)

                sensor_df = spark.read.option("delimiter", ",").schema(schema).csv(file_path)
                sensor_df = (
                    sensor_df.withColumn("ts_min_bignt", F.trim(F.col("ts_min_bignt")))
                    .withColumn("sensor_value", F.trim(F.col("sensor_value")))
                    .withColumnRenamed("sensor_value", sensor_type)
                )

                sensor_df.createOrReplaceTempView(f"df_{sensor_type}")
                dataframes[sensor_type] = sensor_df
                logger.info("[Room %s] %s sensor prepared.", room_name, sensor_type)

            logger.info("[Room %s] Merging sensor data.", room_name)
            query = f"""
            SELECT
                FROM_UNIXTIME(CAST(df_co2.ts_min_bignt AS BIGINT)) as event_ts_min,
                df_co2.ts_min_bignt,
                '{room_name}' as room,
                CAST(df_co2.co2 AS DOUBLE) as co2,
                CAST(df_light.light AS DOUBLE) as light,
                CAST(df_temperature.temperature AS DOUBLE) as temp,
                CAST(df_humidity.humidity AS DOUBLE) as humidity,
                CAST(df_pir.pir AS DOUBLE) as pir
            FROM df_co2
                INNER JOIN df_humidity USING(ts_min_bignt)
                INNER JOIN df_light USING(ts_min_bignt)
                INNER JOIN df_pir USING(ts_min_bignt)
                INNER JOIN df_temperature USING(ts_min_bignt)
            ORDER BY ts_min_bignt
            """
            df = spark.sql(query)
            df = df.withColumn("ts_min_bignt", F.col("ts_min_bignt").cast(LongType()))

        COLUMNS_TO_SEND = [
            "event_ts_min",
            "ts_min_bignt",
            "room",
            "co2",
            "light",
            "temp",
            "humidity",
            "pir",
        ]

        if save_training:
            try:
                logger.info("Processing training data.")
                processed_df = df.select(COLUMNS_TO_SEND)

                if is_first_room:
                    logger.info("Saving first room data to CSV.")
                else:
                    logger.info("Appending data to existing CSV.")

                if save_to_csv(processed_df, is_first_room):
                    logger.info("[Room %s] Training data added to CSV.", room_name)

            except Exception as e:
                logger.error("CSV processing error: %s", str(e))

        kafka_df = df.select(COLUMNS_TO_SEND)
        kafka_df = kafka_df.select(
            F.to_json(F.struct([F.col(c).alias(c) for c in COLUMNS_TO_SEND])).alias("value")
        )

        logger.info("[Room %s] Sending data to Kafka.", room_name)

        retry_count = 3
        while retry_count > 0:
            try:
                kafka_df.write.format("kafka").option(
                    "kafka.bootstrap.servers", "kafka:9092"
                ).option("topic", "office-input").save()

                logger.info("Room %s data successfully written to Kafka.", room_name)
                break

            except Exception as e:
                retry_count -= 1
                if retry_count == 0:
                    raise e
                logger.warning(
                    "[Room %s] Retrying Kafka write (remaining attempts: %d).",
                    room_name,
                    retry_count,
                )
                time.sleep(2)

        for df in dataframes.values():
            df.unpersist()

        return True

    except Exception as e:
        logger.error("Error processing Room %s: %s", room_name, str(e))
        return False


def main():
    logger.info("Initializing sensor data streaming system.")

    try:
        spark = (
            SparkSession.builder.appName("Sensor Data Reader")
            .master("local[2]")
            .config("spark.driver.memory", "1g")
            .config("spark.executor.memory", "1g")
            .config("spark.sql.shuffle.partitions", "10")
            .config("spark.default.parallelism", "10")
            .config("spark.memory.offHeap.enabled", "true")
            .config("spark.memory.offHeap.size", "512m")
            .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.4.1")
            .getOrCreate()
        )

        spark.sparkContext.setLogLevel("ERROR")
        logger.info("Spark session created successfully.")

        directory_path = "/opt/final_project/KETI"
        first_iteration = True
        iteration = 1

        # Clean old CSV
        csv_path = "/opt/data-generator/input/sensors.csv"
        try:
            if os.path.exists(csv_path):
                os.remove(csv_path)
                logger.info("Removed existing training CSV file.")
        except Exception as e:
            logger.warning("CSV cleanup error: %s", str(e))

        while True:
            try:
                if first_iteration:
                    logger.info("First iteration: generating training dataset.")
                logger.info("Starting iteration %d.", iteration)

                sorted_rooms = sorted(os.listdir(directory_path))
                for idx, room_name in enumerate(sorted_rooms):
                    if not os.path.isdir(os.path.join(directory_path, room_name)):
                        continue

                    is_first_room = idx == 0
                    success = process_room_data(
                        spark,
                        room_name,
                        directory_path,
                        save_training=first_iteration,
                        is_first_room=is_first_room,
                    )

                    if success:
                        time.sleep(1)
                    else:
                        logger.warning(
                            "Error processing Room %s; moving to next room.", room_name
                        )
                        time.sleep(3)

                if first_iteration:
                    first_iteration = False
                    logger.info(
                        "Training data created at /opt/data-generator/input/sensors.csv. Model training can now begin."
                    )

                logger.info("Iteration %d completed. Waiting 30 seconds.", iteration)

                iteration += 1
                time.sleep(30)

            except Exception as e:
                logger.error("Error during iteration %d: %s", iteration, str(e))
                logger.warning("Retrying in 5 seconds.")
                time.sleep(5)

    except KeyboardInterrupt:
        logger.warning("Stopped by user.")
    except Exception as e:
        logger.error("Critical system error: %s", str(e))
    finally:
        if "spark" in locals():
            spark.stop()
        logger.warning("System shut down.")


if __name__ == "__main__":
    main()
