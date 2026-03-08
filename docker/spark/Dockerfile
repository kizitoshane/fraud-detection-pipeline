FROM bitnami/spark:3.5.1

# Switch to root to install deps
USER root

# Install Python packages needed by streaming job
RUN pip install --no-cache-dir \
    confluent-kafka==2.3.0 \
    pydantic==2.6.1 \
    pydantic-settings==2.2.1 \
    mlflow==2.10.2 \
    xgboost==2.0.3 \
    scikit-learn==1.4.0 \
    numpy==1.26.4 \
    pandas==2.2.0 \
    redis==5.0.1 \
    hiredis==2.3.2 \
    psycopg2-binary==2.9.9 \
    prometheus-client==0.19.0 \
    structlog==24.1.0 \
    python-dotenv==1.0.1 \
    tenacity==8.2.3

# Download JDBC driver & Kafka connector JARs to the Spark jars directory
RUN curl -fsSL https://jdbc.postgresql.org/download/postgresql-42.7.1.jar \
    -o /opt/bitnami/spark/jars/postgresql-42.7.1.jar

ENV PYTHONPATH=/opt/spark/jobs:/opt/models

USER 1001
