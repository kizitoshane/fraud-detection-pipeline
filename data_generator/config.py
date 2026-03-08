"""
data_generator/config.py
─────────────────────────
Pydantic-settings based configuration — all values can be overridden
via environment variables or a .env file, following 12-Factor App principles.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class GeneratorConfig(BaseSettings):
    """Configuration for the transaction data generator."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Kafka
    kafka_bootstrap_servers: str = Field(default="localhost:9092", alias="KAFKA_BOOTSTRAP_SERVERS")
    kafka_topic_raw: str = Field(default="transactions_raw", alias="KAFKA_TOPIC_RAW")
    schema_registry_url: str = Field(default="http://localhost:8081", alias="KAFKA_SCHEMA_REGISTRY_URL")

    # Generator behaviour
    tps: int = Field(default=20, ge=1, le=5000, description="Target transactions per second")
    fraud_rate: float = Field(default=0.10, ge=0.0, le=1.0, description="Fraction of injected fraud")
    num_users: int = Field(default=5000, ge=100, description="Simulated user pool size")
    seed: int = Field(default=42, description="Random seed for reproducibility")
    duration: int = Field(default=0, ge=0, description="Run duration seconds (0 = infinite)")

    # Output
    output_mode: str = Field(default="kafka", description="kafka | stdout | file")
    output_file: str = Field(default="/tmp/transactions.jsonl", description="Used when output_mode=file")

    # Logging
    log_level: str = Field(default="INFO")
    metrics_port: int = Field(default=8001, description="Prometheus metrics HTTP port")


# Singleton config instance
_config: GeneratorConfig | None = None


def get_config() -> GeneratorConfig:
    global _config
    if _config is None:
        _config = GeneratorConfig()
    return _config
