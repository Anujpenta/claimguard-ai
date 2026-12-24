"""Redis access: rate limiter, idempotency locks and the intake queue."""

import hashlib
import math
from uuid import UUID

from redis.asyncio import Redis
from redis.exceptions import RedisError

from claimguard.config import Settings

# Uses the Redis clock so every API replica shares one time source.
_TOKEN_BUCKET_LUA = """
local capacity = tonumber(ARGV[1])
local refill = tonumber(ARGV[2])
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
local bucket = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(bucket[1]) or capacity
local ts = tonumber(bucket[2]) or now
tokens = math.min(capacity, tokens + math.max(0, now - ts) * refill)
local wait_ms = 0
if tokens >= 1 then
  tokens = tokens - 1
else
  wait_ms = math.ceil((1 - tokens) / refill * 1000)
end
redis.call('HSET', KEYS[1],
  'tokens', string.format('%.6f', tokens), 'ts', string.format('%.6f', now))
redis.call('EXPIRE', KEYS[1], math.ceil(capacity / refill) + 1)
return wait_ms
"""

# Delete the lock only if this request still owns it.
_RELEASE_LOCK_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  return redis.call('DEL', KEYS[1])
end
return 0
"""


class RedisClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._prefix = settings.redis_key_prefix
        # socket_timeout must stay above the longest blocking pop.
        self.redis: Redis = Redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_timeout=10,
            socket_connect_timeout=3,
        )
        self._token_bucket = self.redis.register_script(_TOKEN_BUCKET_LUA)
        self._release_lock = self.redis.register_script(_RELEASE_LOCK_LUA)
        self.queue_key = f"{self._prefix}:queue:intake"

    async def close(self) -> None:
        await self.redis.aclose()

    async def ping(self) -> bool:
        try:
            return bool(await self.redis.ping())
        except (RedisError, OSError):
            return False

    async def take_token(self, client_id: str) -> int:
        """Take one token. Returns 0 if allowed, else whole seconds to wait."""
        wait_ms = await self._token_bucket(
            keys=[f"{self._prefix}:ratelimit:{_digest(client_id)}"],
            args=[self._settings.rate_limit_capacity, self._settings.rate_limit_refill_per_sec],
        )
        return math.ceil(int(wait_ms) / 1000)

    async def acquire_idempotency(self, key: str, request_hash: str, claim_id: UUID) -> str | None:
        """Atomically claim a key.

        Returns None if this request now owns it, else the request hash that does.
        """
        lock_key = self._idempotency_key(key)
        value = f"{request_hash}:{claim_id}"
        # Retried once in case the existing lock disappears between SET and GET.
        for _ in range(2):
            if await self.redis.set(
                lock_key, value, nx=True, ex=self._settings.idempotency_ttl_seconds
            ):
                return None
            existing = await self.redis.get(lock_key)
            if existing is not None:
                return str(existing).split(":", 1)[0]
        return request_hash

    async def release_idempotency(self, key: str, request_hash: str, claim_id: UUID) -> None:
        await self._release_lock(
            keys=[self._idempotency_key(key)], args=[f"{request_hash}:{claim_id}"]
        )

    async def enqueue_claim(self, claim_id: UUID) -> None:
        await self.redis.lpush(self.queue_key, str(claim_id))

    async def dequeue_claim(self, timeout_seconds: int) -> str | None:
        """Pop the oldest job, waiting up to timeout_seconds (at least 1)."""
        item = await self.redis.brpop([self.queue_key], timeout=max(1, timeout_seconds))
        return None if item is None else str(item[1])

    async def queue_length(self) -> int:
        return int(await self.redis.llen(self.queue_key))

    def _idempotency_key(self, key: str) -> str:
        return f"{self._prefix}:idempotency:{_digest(key)}"


def _digest(value: str) -> str:
    """Hash caller-supplied values so identifiers never appear in Redis key names."""
    return hashlib.sha256(value.encode()).hexdigest()
