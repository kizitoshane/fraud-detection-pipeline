FROM apache/airflow:2.8.1-python3.11

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64

USER airflow

RUN pip install --no-cache-dir \
    apache-airflow-providers-postgres==5.10.2 \
    apache-airflow-providers-redis==3.7.1 \
    confluent-kafka==2.3.0 \
    pydantic==2.6.1 \
    mlflow==2.10.2 \
    xgboost==2.0.3 \
    scikit-learn==1.4.0 \
    numpy==1.26.4 \
    pandas==2.2.0 \
    great-expectations==0.18.9 \
    structlog==24.1.0 \
    python-dotenv==1.0.1 \
    tenacity==8.2.3

WORKDIR /opt/airflow
