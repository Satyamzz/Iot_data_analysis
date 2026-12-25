# Real-time IoT Sensor Analytics and Prediction

This project replays the KETI room sensor CSV files through Kafka, processes the readings with Spark, stores sensor events in Elasticsearch, and publishes activity predictions to Kafka.

## Architecture

```text
data/KETI/<room>/*.csv
  -> stream_reader.py (join sensor rows, publish JSON, create training CSV)
  -> Kafka: office-input
       -> spark_to_elasticsearch_wo_functions.py -> Elasticsearch: office_input -> Kibana
       -> spark_ml_stream.py -> office-activity / office-no-activity

model_training.py reads the generated CSV and saves a Logistic Regression model
for spark_ml_stream.py to load.
```

The source CSVs are replayed repeatedly; this setup simulates a stream and does not connect to live sensors. Compose starts the infrastructure and an idle Spark container. Start the Python jobs manually in the order below.

## Run locally with Docker Compose

Requirements: Docker Compose and at least 8 GB RAM. On Linux, Elasticsearch may require `vm.max_map_count=262144`.

1. Start the services and wait for Compose health checks and Kafka topic initialization:

   ```bash
   docker compose -f docker/docker-compose.yml up -d --build
   ```

2. Start ingestion in a terminal. It continuously replays the sensor readings and creates `/opt/data-generator/input/sensors.csv` during its first pass:

   ```bash
   docker compose -f docker/docker-compose.yml exec spark-app python /app/stream_reader.py
   ```

3. After the first room has been processed and the training CSV appears, train the model from another terminal:

   ```bash
   docker compose -f docker/docker-compose.yml exec spark-app python /app/model_training.py
   ```

4. Start the Elasticsearch stream consumer in a separate terminal:

   ```bash
   docker compose -f docker/docker-compose.yml exec spark-app python /app/spark_to_elasticsearch_wo_functions.py
   ```

5. Start the ML stream consumer in another terminal:

   ```bash
   docker compose -f docker/docker-compose.yml exec spark-app python /app/spark_ml_stream.py
   ```

The ML consumer expects JSON messages from `office-input`. The Elasticsearch index is retained across restarts; delete it manually only when intentionally clearing stored data. Elasticsearch is available at `http://localhost:9200`, and Kibana at `http://localhost:5601`.

To stop the stack, run:

```bash
docker compose -f docker/docker-compose.yml down
```

## Kafka topics

- `office-input`: joined sensor events in JSON format.
- `office-activity`: predictions classified as movement.
- `office-no-activity`: predictions classified as no movement.
- `test-topic`: reserved for connection checks.

## EDA and model results

See [analysis/README.md](analysis/README.md) for EDA visuals, summary statistics, the joined sensor snapshot, and instructions for saving model evaluation metrics.
