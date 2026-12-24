"""Application settings, read from the environment or a local .env file."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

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

    # API keys as "actor_id:role:key", comma-separated. Without any, review endpoints refuse all.
    auth_api_keys: SecretStr | None = None
    # Lets requests without a key act as "intake" on the intake endpoints. Turn off outside demos.
    auth_anonymous_intake: bool = True

    # Demo conveniences, off unless enabled. The first loads the demo claims into an empty
    # database; the second lets the UI fetch the public "dev-" keys and sample bills.
    auto_seed_demo: bool = False
    demo_ui_role_switcher: bool = False

    # "gemini" makes live, billable calls. "replay" returns recorded Gemini replies for the demo
    # claims, free and offline. "fake" is a simple offline stand-in, used by the tests.
    gemini_provider: Literal["fake", "replay", "gemini"] = "fake"
    recordings_path: Path = Path("fixtures/recordings/gemini.json")
    # Worker only. Without it, live adjudication is routed to a human.
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_thinking_level: Literal["minimal", "low", "medium", "high"] = "medium"
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_timeout_seconds: float = Field(default=30, gt=0)
    # USD per million tokens, for cost estimates only.
    gemini_input_price: float = Field(default=0.30, ge=0)
    gemini_output_price: float = Field(default=2.50, ge=0)

    retrieval_top_k: int = Field(default=6, ge=1, le=20)
    # Minimum cosine similarity for a clause to count as evidence. None: the embedder's default.
    retrieval_min_similarity: float | None = Field(default=None, ge=0, le=1)

    log_level: str = "INFO"
