#!/bin/bash
set -e

# Install PostgreSQL driver
pip install psycopg2-binary -q

# Wait for PostgreSQL to be ready
echo "Waiting for PostgreSQL..."
until python -c "import psycopg2; psycopg2.connect('$MLFLOW_BACKEND_STORE_URI')" 2>/dev/null; do
  sleep 2
done
echo "PostgreSQL is ready!"

# Start MLflow server
exec mlflow server \
  --host 0.0.0.0 \
  --port 5000 \
  --backend-store-uri "$MLFLOW_BACKEND_STORE_URI" \
  --default-artifact-root "$MLFLOW_DEFAULT_ARTIFACT_ROOT"
