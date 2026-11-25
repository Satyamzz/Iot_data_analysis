FROM python:3.10-slim-bullseye

ENV DEBIAN_FRONTEND=noninteractive
ENV SPARK_VERSION=3.4.1
ENV HADOOP_VERSION=3
ENV SPARK_HOME=/opt/spark
ENV JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
ENV PATH="${SPARK_HOME}/bin:${PATH}"

# Install Java 11 and utilities
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        openjdk-11-jdk-headless \
        curl \
        procps \
        tar \
        gzip && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Download and install Apache Spark 3.4.1
RUN curl -fsSL "https://archive.apache.org/dist/spark/spark-${SPARK_VERSION}/spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION}.tgz" \
    | tar -xz -C /opt && \
    mv "/opt/spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION}" "${SPARK_HOME}"

# Create directories expected by pipeline scripts
RUN mkdir -p /opt/spark/ml_model \
             /opt/data-generator/input \
             /opt/final_project/KETI \
             /tmp/streaming/kafka_office_input \
             /app

WORKDIR /app

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

CMD ["tail", "-f", "/dev/null"]

