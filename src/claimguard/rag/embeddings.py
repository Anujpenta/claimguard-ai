"""Text embeddings, plus the HTTP and retry code shared by all Gemini calls."""

import asyncio
import hashlib
import math
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Protocol, TypeVar

import httpx

from claimguard.config import Settings

DIMENSIONS = 768
MAX_RETRIES = 2
_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
# batchEmbedContents accepts at most 100 texts.
_BATCH_SIZE = 100

Sleep = Callable[[float], Awaitable[None]]
T = TypeVar("T")


class ProviderError(Exception):
    """A failed call. `reason` is safe to log and audit: it never holds request content."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class RetryableProviderError(ProviderError):
    pass


async def with_retries(call: Callable[[], Awaitable[T]], sleep: Sleep = asyncio.sleep) -> T:
    """Retry timeouts, 429s, server errors and invalid replies, waiting 1 s and then 2 s."""
    for attempt in range(MAX_RETRIES):
        try:
            return await call()
        except RetryableProviderError:
            await sleep(2.0**attempt)
    return await call()


class GeminiHttp:
    def __init__(
        self,
        api_key: str,
        timeout_seconds: float,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        # Sent as a header, never in the URL, so that it cannot end up in URL logs.
        self._headers = {"x-goog-api-key": api_key}
        self._timeout = timeout_seconds
        self._transport = transport

    async def post(self, model: str, method: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout, transport=self._transport
            ) as client:
                response = await client.post(
                    f"{_BASE_URL}/{model}:{method}", json=body, headers=self._headers
                )
        except httpx.TimeoutException:
            raise RetryableProviderError("timeout") from None
        except httpx.TransportError:
            raise RetryableProviderError("connection_error") from None
        if response.status_code == 429 or response.status_code >= 500:
            raise RetryableProviderError(f"http_{response.status_code}")
        if response.status_code != 200:
            raise ProviderError(f"http_{response.status_code}")
        try:
            data = response.json()
        except ValueError:
            raise RetryableProviderError("invalid_response") from None
        if not isinstance(data, dict):
            raise RetryableProviderError("invalid_response")
        return data


class Embedder(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def min_similarity(self) -> float:
        """Default cosine similarity at which a clause counts as relevant for this model."""
        ...

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class GeminiEmbedder:
    # Set from the 9 demo claims with gemini-embedding-001: clauses that decide a claim scored
    # 0.64-0.74, and the best clause of an unrelated policy 0.53-0.64. Needs a larger set, and new
    # values for any other model, before real use.
    min_similarity = 0.60

    def __init__(self, http: GeminiHttp, model: str) -> None:
        self._http = http
        self.model_name = model

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _BATCH_SIZE):
            batch = texts[start : start + _BATCH_SIZE]
            vectors += await self._embed(batch, "RETRIEVAL_DOCUMENT", "title: none | text: ")
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text], "RETRIEVAL_QUERY", "task: search result | query: "))[0]

    async def _embed(self, texts: Sequence[str], task: str, prefix: str) -> list[list[float]]:
        # gemini-embedding-001 takes a task type; later models expect a text prefix instead.
        takes_task = self.model_name == "gemini-embedding-001"
        requests = [
            {
                "model": f"models/{self.model_name}",
                "content": {"parts": [{"text": text if takes_task else prefix + text}]},
                "outputDimensionality": DIMENSIONS,
                **({"taskType": task} if takes_task else {}),
            }
            for text in texts
        ]
        data = await self._http.post(
            self.model_name, "batchEmbedContents", {"requests": requests}
        )
        try:
            vectors = [[float(x) for x in item["values"]] for item in data["embeddings"]]
        except (KeyError, TypeError, ValueError):
            raise RetryableProviderError("invalid_embedding") from None
        if len(vectors) != len(texts) or any(len(v) != DIMENSIONS for v in vectors):
            raise RetryableProviderError("invalid_embedding")
        return vectors


class FakeEmbedder:
    """Offline bag-of-words vectors: texts that share word stems are similar."""

    model_name = "fake-embedding"
    min_similarity = 0.12

    _STOP_WORDS = frozenset(
        """
        about after also and any are because been before but caused claim claims cover covered
        did does for from had has have her his including into its least let more need needed needs
        not only other our out over paid pay policy she than that the their them then there these
        they this under unless was were when which while who will with within you your
        """.split()
    )

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * DIMENSIONS
        words = set(re.findall(r"[a-z]{3,}", text.lower())) - self._STOP_WORDS
        for stem in {word[:6] for word in words}:
            digest = hashlib.sha256(stem.encode()).digest()
            # Several signed dimensions per word, so that hash collisions cancel out.
            for start in range(0, 32, 4):
                number = int.from_bytes(digest[start : start + 4])
                vector[1 + (number >> 1) % (DIMENSIONS - 1)] += 1.0 if number & 1 else -1.0
        # Dimension 0 keeps wordless text from becoming a zero vector, which has no direction.
        vector[0] = 0.0 if words else 1.0
        norm = math.sqrt(sum(x * x for x in vector))
        return [x / norm for x in vector]


def build_embedder(settings: Settings) -> Embedder | None:
    """Return the configured embedder, or None if live mode has no API key."""
    if settings.gemini_provider == "fake":
        return FakeEmbedder()
    if settings.gemini_provider == "replay":
        from claimguard.rag.recordings import Recordings, ReplayEmbedder

        return ReplayEmbedder(
            Recordings(settings.recordings_path), settings.gemini_embedding_model
        )
    http = build_http(settings)
    return GeminiEmbedder(http, settings.gemini_embedding_model) if http else None


def build_http(settings: Settings) -> GeminiHttp | None:
    if settings.gemini_api_key is None:
        return None
    return GeminiHttp(settings.gemini_api_key.get_secret_value(), settings.gemini_timeout_seconds)
