.PHONY: help up down build generate fraud-burst train db-shell kafka-topics lint test test-unit test-integration clean logs

# ─── Styles ───────────────────────────────────────────────────────────────────
BOLD  := $(shell tput bold 2>/dev/null || echo '')
RESET := $(shell tput sgr0 2>/dev/null || echo '')
GREEN := $(shell tput setaf 2 2>/dev/null || echo '')
CYAN  := $(shell tput setaf 6 2>/dev/null || echo '')

help: ## Show this help
	@echo ""
	@echo "$(BOLD)Real-Time Fraud Detection Pipeline$(RESET)"
	@echo "$(CYAN)────────────────────────────────────────────────────────$(RESET)"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "  $(GREEN)%-20s$(RESET) %s\n", $$1, $$2}'
	@echo ""

# ─── Infrastructure ───────────────────────────────────────────────────────────
up: ## Start the full stack (Kafka, Spark, PG, Redis, Airflow, Grafana)
	@echo "$(BOLD)Starting infrastructure...$(RESET)"
	docker compose -f docker/docker-compose.yml up -d
	@echo "$(GREEN)✓ Stack is up. Waiting for Kafka to be ready...$(RESET)"
	@sleep 15
	$(MAKE) kafka-topics
	@echo ""
	@echo "$(BOLD)Services:$(RESET)"
	@echo "  Kafka UI       → http://localhost:8090"
	@echo "  Spark Master   → http://localhost:8085"
	@echo "  MLflow         → http://localhost:5001"
	@echo "  Airflow        → http://localhost:8080  (airflow/airflow)"
	@echo "  Grafana        → http://localhost:3000  (admin/admin)"
	@echo "  Streamlit      → run 'make dashboard'"
	@echo ""

down: ## Stop and remove all containers
	docker compose -f docker/docker-compose.yml down -v

restart: ## Restart all containers
	$(MAKE) down
	$(MAKE) up

build: ## Build custom Docker images (Spark, Airflow)
	docker compose -f docker/docker-compose.yml build

logs: ## Follow logs for all services
	docker compose -f docker/docker-compose.yml logs -f

logs-%: ## Follow logs for a specific service: make logs-kafka
	docker compose -f docker/docker-compose.yml logs -f $*

# ─── Kafka ────────────────────────────────────────────────────────────────────
kafka-topics: ## Create required Kafka topics
	@echo "$(BOLD)Creating Kafka topics...$(RESET)"
	docker exec fraud-kafka kafka-topics --bootstrap-server localhost:9092 \
	  --create --if-not-exists --topic transactions_raw \
	  --partitions 12 --replication-factor 1
	docker exec fraud-kafka kafka-topics --bootstrap-server localhost:9092 \
	  --create --if-not-exists --topic transactions_scored \
	  --partitions 12 --replication-factor 1
	docker exec fraud-kafka kafka-topics --bootstrap-server localhost:9092 \
	  --create --if-not-exists --topic fraud_alerts \
	  --partitions 3 --replication-factor 1
	@echo "$(GREEN)✓ Kafka topics created.$(RESET)"

kafka-list: ## List Kafka topics
	docker exec fraud-kafka kafka-topics --bootstrap-server localhost:9092 --list

kafka-consume-raw: ## Consume messages from transactions_raw topic
	docker exec -it fraud-kafka kafka-console-consumer \
	  --bootstrap-server localhost:9092 \
	  --topic transactions_raw --from-beginning

kafka-consume-alerts: ## Consume messages from fraud_alerts topic
	docker exec -it fraud-kafka kafka-console-consumer \
	  --bootstrap-server localhost:9092 \
	  --topic fraud_alerts --from-beginning

# ─── Data Generator ───────────────────────────────────────────────────────────
generate: ## Start transaction producer (20 TPS, normal mode)
	@echo "$(BOLD)Starting transaction generator at 20 TPS...$(RESET)"
	python -m data_generator.producer --tps 20

generate-fast: ## Start transaction producer at 200 TPS (load test)
	python -m data_generator.producer --tps 200 --mode burst

fraud-burst: ## Inject 100% fraudulent transactions for 60s (verify alerting)
	@echo "$(BOLD)Injecting fraud burst for 60 seconds...$(RESET)"
	python -m data_generator.producer --tps 50 --fraud-rate 1.0 --duration 60

# ─── ML Model ─────────────────────────────────────────────────────────────────
train: ## Train the XGBoost fraud model and log to MLflow
	@echo "$(BOLD)Training fraud detection model...$(RESET)"
	python -m models.train_model
	@echo "$(GREEN)✓ Model trained and logged to MLflow at http://localhost:5001$(RESET)"

evaluate: ## Evaluate the current production model
	python -m models.evaluate_model

# ─── Spark ────────────────────────────────────────────────────────────────────
spark-submit: ## Submit the Spark streaming job
	@echo "$(BOLD)Submitting Spark streaming job...$(RESET)"
	docker exec fraud-spark-master spark-submit \
	  --master spark://spark-master:7077 \
	  --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0,\
	org.postgresql:postgresql:42.7.1 \
	  /opt/spark/jobs/fraud_detection.py

# ─── Database ─────────────────────────────────────────────────────────────────
db-shell: ## Open a psql shell to the fraud_detection database
	docker exec -it fraud-postgres psql -U fraud_user -d fraud_detection

db-migrate: ## Run Alembic database migrations
	alembic upgrade head

db-init: ## Initialize database schema
	docker exec -it fraud-postgres psql -U fraud_user -d fraud_detection -f /docker-entrypoint-initdb.d/schema.sql

db-stats: ## Show fraud detection statistics
	docker exec -it fraud-postgres psql -U fraud_user -d fraud_detection -c \
	  "SELECT \
	     (SELECT count(*) FROM transactions) as total_transactions, \
	     (SELECT count(*) FROM fraud_predictions WHERE fraud_probability > 0.75) as total_alerts, \
	     (SELECT round(count(*) FILTER (WHERE fraud_probability > 0.75)::numeric / nullif(count(*),0) * 100, 4) FROM fraud_predictions) as fraud_rate_pct;"

# ─── Dashboard ────────────────────────────────────────────────────────────────
dashboard: ## Start the Streamlit real-time dashboard
	@echo "$(BOLD)Starting Streamlit dashboard at http://localhost:8501$(RESET)"
	streamlit run dashboard/streamlit_app.py \
	  --server.port 8501 \
	  --server.headless true \
	  --browser.gatherUsageStats false

# ─── Testing ──────────────────────────────────────────────────────────────────
lint: ## Run ruff linter + mypy type checker
	ruff check .
	mypy data_generator/ models/ spark_streaming/ alert_service/ database/

format: ## Auto-format code with black
	black . --line-length 100

test: ## Run all tests (unit + integration)
	pytest tests/ -v --cov=. --cov-report=term-missing --cov-report=html:htmlcov

test-unit: ## Run unit tests only (no Docker deps)
	pytest tests/unit/ -v -m unit --cov=. --cov-report=term-missing

test-integration: ## Run integration tests (requires Docker stack)
	pytest tests/integration/ -v -m integration --timeout=60

# ─── Airflow ──────────────────────────────────────────────────────────────────
airflow-trigger: ## Trigger the fraud_pipeline DAG manually
	docker exec fraud-airflow-scheduler airflow dags trigger fraud_pipeline_dag

dq-check: ## Run Great Expectations data quality suite
	python -m airflow.dags.data_quality_dag

# ─── Cleanup ──────────────────────────────────────────────────────────────────
clean: ## Remove Python cache, test artifacts, local mlruns
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	rm -rf htmlcov/ .coverage mlruns/ .mypy_cache/ .ruff_cache/
	@echo "$(GREEN)✓ Cleaned.$(RESET)"

clean-docker: ## Remove Docker volumes (WARNING: destroys all data)
	docker compose -f docker/docker-compose.yml down -v --remove-orphans
	docker system prune -f

# ─── Shortcuts ────────────────────────────────────────────────────────────────
dev: up train ## Full dev bootstrap: start stack + train model
	@echo "$(GREEN)✓ Dev environment ready. Run 'make generate' in a separate terminal.$(RESET)"
