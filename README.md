# Real-time-IoT-Sensor-Data-Analytics-and-Prediction-System 

![System_architecture](https://github.com/user-attachments/assets/5389dfc7-fd3e-4d45-8e2c-d44e12de8db1)

## Project Overview
This project implements a real-time data processing pipeline for analyzing sensor data from office buildings. It processes various sensor readings including temperature, humidity, CO2, and motion data, visualizes them in real-time, and makes ML predictions for activity detection.

## Pipeline (`src/`)
- **Combined preprocessing and streaming** ([stream_reader.py](src/stream_reader.py)) for fast data ingestion into Kafka.
- **Real-time Elasticsearch ingestion** ([spark_to_elasticsearch_wo_functions.py](src/spark_to_elasticsearch_wo_functions.py)).
- **ML model training & live prediction** ([model_training.py](src/model_training.py), [spark_ml_stream.py](src/spark_ml_stream.py)).
- **Dockerized setup** ([docker-compose.yml](docker/docker-compose.yml)) for Kafka, Spark, Elasticsearch, and Kibana.

## Technologies Used
- **Docker**  
- **Apache Kafka**  
- **Apache Spark**  
- **Elasticsearch**  
- **Kibana**  
- **Python (PySpark, pandas)**  
- **Machine Learning (PySpark MLlib)**  

This project enables real-time monitoring of sensor data, environmental analytics, and motion detection.
