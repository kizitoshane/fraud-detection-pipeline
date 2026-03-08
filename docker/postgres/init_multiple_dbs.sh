#!/bin/bash
# Create multiple PostgreSQL databases during initialization.
# Used by fraud_detection (app) and airflow (orchestrator).
set -e

function create_database() {
    local database=$1
    echo "  Creating database '$database'"
    psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" <<-EOSQL
        CREATE DATABASE $database;
        GRANT ALL PRIVILEGES ON DATABASE $database TO $POSTGRES_USER;
EOSQL
}

echo "Creating additional databases..."
create_database airflow
echo "Done."
