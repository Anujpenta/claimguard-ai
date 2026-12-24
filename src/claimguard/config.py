"""Application settings, read from the environment or a local .env file."""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Required on purpose: connection strings carry credentials, so there is no default.
    database_url: str
    redis_url: str
    redis_key_prefix: str = "claimguard"

    rate_limit_capacity: int = Field(default=10, ge=1)
    rate_limit_refill_per_sec: float = Field(default=2.0, gt=0)
    idempotency_ttl_seconds: int = Field(default=86_400, ge=1)
    # How long a claim or attachment may stay unprocessed before an idle worker re-enqueues it.
    stale_pending_seconds: int = Field(default=30, ge=0)

    storage_root: Path = Path("./data/attachments")
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1)
    # Needed by the worker only, so the API can start without it. Vault checks its length.
    pii_vault_pepper: SecretStr | None = None

    log_level: str = "INFO"
