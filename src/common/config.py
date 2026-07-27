from __future__ import annotations

"""Application configuration management using pydantic-settings.

Supports loading from:
- Default values (defined in this file)
- .env file (local development)
- Environment variables (production / container)
- YAML config files (per environment)
- Nacos dynamic config (optional, production)
"""

from functools import lru_cache
from pathlib import Path
from typing import Optional

import yaml
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseSettings(BaseSettings):
    """Database configuration."""

    url: str = Field(
        default="postgresql+asyncpg://agent:agent123@localhost:5432/ai_agent",
        alias="DATABASE_URL",
    )
    pool_size: int = Field(default=20, alias="DATABASE_POOL_SIZE")
    max_overflow: int = Field(default=10, alias="DATABASE_MAX_OVERFLOW")
    pool_timeout: int = Field(default=30, alias="DATABASE_POOL_TIMEOUT")
    echo: bool = Field(default=False, alias="DATABASE_ECHO")

    @property
    def sync_url(self) -> str:
        """Return synchronous database URL for Alembic migrations."""
        return self.url.replace("+asyncpg", "")


class RedisSettings(BaseSettings):
    """Redis configuration."""

    url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")
    password: Optional[str] = Field(default=None, alias="REDIS_PASSWORD")
    max_connections: int = Field(default=50, alias="REDIS_MAX_CONNECTIONS")


class MilvusSettings(BaseSettings):
    """Milvus vector database configuration."""

    host: str = Field(default="localhost", alias="MILVUS_HOST")
    port: int = Field(default=19530, alias="MILVUS_PORT")
    user: Optional[str] = Field(default=None, alias="MILVUS_USER")
    password: Optional[str] = Field(default=None, alias="MILVUS_PASSWORD")
    database: str = Field(default="default", alias="MILVUS_DATABASE")


class MinIOSettings(BaseSettings):
    """MinIO / S3 object storage configuration."""

    endpoint: str = Field(default="localhost:9000", alias="MINIO_ENDPOINT")
    access_key: str = Field(default="minioadmin", alias="MINIO_ACCESS_KEY")
    secret_key: str = Field(default="minioadmin", alias="MINIO_SECRET_KEY")
    bucket: str = Field(default="ai-agent-documents", alias="MINIO_BUCKET")
    secure: bool = Field(default=False, alias="MINIO_SECURE")


class LLMSettings(BaseSettings):
    """LLM Gateway configuration."""

    endpoint: str = Field(default="http://localhost:8080/v1", alias="LLM_ENDPOINT")
    api_key: Optional[str] = Field(default=None, alias="LLM_API_KEY")
    default_model: str = Field(
        default="qwen2.5-72b-instruct", alias="LLM_DEFAULT_MODEL"
    )
    fallback_model: str = Field(
        default="qwen2.5-7b-instruct", alias="LLM_FALLBACK_MODEL"
    )
    embedding_endpoint: str = Field(
        default="http://localhost:8081/v1", alias="EMBEDDING_ENDPOINT"
    )
    embedding_model: str = Field(
        default="bge-large-zh-v1.5", alias="EMBEDDING_MODEL"
    )
    reranker_model: str = Field(
        default="BAAI/bge-reranker-v2-m3", alias="RERANKER_MODEL"
    )
    max_context_tokens: int = Field(default=8192, alias="LLM_MAX_CONTEXT_TOKENS")
    max_response_tokens: int = Field(default=2048, alias="LLM_MAX_RESPONSE_TOKENS")
    request_timeout: int = Field(default=300, alias="LLM_REQUEST_TIMEOUT")


class SecuritySettings(BaseSettings):
    """Security configuration."""

    jwt_secret_key: str = Field(
        default="change-me-in-production", alias="JWT_SECRET_KEY"
    )
    jwt_algorithm: str = Field(default="HS256", alias="JWT_ALGORITHM")
    jwt_access_token_expire_minutes: int = Field(
        default=30, alias="JWT_ACCESS_TOKEN_EXPIRE_MINUTES"
    )
    jwt_refresh_token_expire_days: int = Field(
        default=7, alias="JWT_REFRESH_TOKEN_EXPIRE_DAYS"
    )
    api_key_header: str = Field(default="X-API-Key", alias="API_KEY_HEADER")
    sensitive_words_file: Optional[str] = Field(
        default=None, alias="SENSITIVE_WORDS_FILE"
    )


class RateLimitSettings(BaseSettings):
    """Rate limiting configuration."""

    enabled: bool = Field(default=True, alias="RATE_LIMIT_ENABLED")
    global_rate_limit: int = Field(default=1000, alias="GLOBAL_RATE_LIMIT")
    user_rate_limit: int = Field(default=10, alias="USER_RATE_LIMIT")
    daily_token_limit: int = Field(default=1_000_000, alias="DEFAULT_DAILY_TOKEN_LIMIT")
    monthly_token_limit: int = Field(
        default=30_000_000, alias="DEFAULT_MONTHLY_TOKEN_LIMIT"
    )


class MonitoringSettings(BaseSettings):
    """Observability configuration."""

    prometheus_enabled: bool = Field(default=True, alias="PROMETHEUS_ENABLED")
    prometheus_port: int = Field(default=9090, alias="PROMETHEUS_PORT")
    otel_exporter_jaeger_endpoint: str = Field(
        default="http://localhost:14268/api/traces",
        alias="OTEL_EXPORTER_JAEGER_ENDPOINT",
    )
    otel_service_name: str = Field(
        default="ai-agent-platform", alias="OTEL_SERVICE_NAME"
    )
    otel_sample_rate: float = Field(default=0.1, alias="OTEL_SAMPLE_RATE")


class FeatureFlags(BaseSettings):
    """Feature flags for gradual rollout."""

    rag_enabled: bool = Field(default=True, alias="FEATURE_RAG_ENABLED")
    agent_enabled: bool = Field(default=True, alias="FEATURE_AGENT_ENABLED")
    multi_tenant: bool = Field(default=True, alias="FEATURE_MULTI_TENANT")
    semantic_cache: bool = Field(default=True, alias="FEATURE_SEMANTIC_CACHE")


class Settings(BaseSettings):
    """Root settings aggregating all configuration groups."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_env: str = Field(default="dev", alias="APP_ENV")
    app_name: str = Field(default="ai-agent-platform", alias="APP_NAME")
    app_version: str = Field(default="0.1.0", alias="APP_VERSION")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    debug: bool = Field(default=False, alias="DEBUG")

    # Server
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    workers: int = Field(default=4, alias="WORKERS")

    # Sub-configurations
    database: DatabaseSettings = DatabaseSettings()
    redis: RedisSettings = RedisSettings()
    milvus: MilvusSettings = MilvusSettings()
    minio: MinIOSettings = MinIOSettings()
    llm: LLMSettings = LLMSettings()
    security: SecuritySettings = SecuritySettings()
    rate_limit: RateLimitSettings = RateLimitSettings()
    monitoring: MonitoringSettings = MonitoringSettings()
    features: FeatureFlags = FeatureFlags()

    @field_validator("log_level", mode="before")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid_levels:
            raise ValueError(f"Invalid log level: {v}. Must be one of {valid_levels}")
        return upper

    def load_yaml_config(self, config_path: str | Path) -> None:
        """Load additional configuration from YAML file.

        Args:
            config_path: Path to the YAML configuration file.
        """
        path = Path(config_path)
        if not path.exists():
            return

        with open(path) as f:
            yaml_config = yaml.safe_load(f)

        if yaml_config:
            for key, value in yaml_config.items():
                if hasattr(self, key):
                    setattr(self, key, value)

    @property
    def is_development(self) -> bool:
        return self.app_env == "dev"

    @property
    def is_production(self) -> bool:
        return self.app_env == "prod"


@lru_cache()
def get_settings() -> Settings:
    """Return cached settings instance."""
    settings = Settings()

    # Load environment-specific YAML config
    config_dir = Path(__file__).parent.parent.parent / "configs"
    env_config = config_dir / f"{settings.app_env}.yaml"
    base_config = config_dir / "base.yaml"

    if base_config.exists():
        settings.load_yaml_config(base_config)
    if env_config.exists():
        settings.load_yaml_config(env_config)

    return settings


# Global settings instance
settings = get_settings()
