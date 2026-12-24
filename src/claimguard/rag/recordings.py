"""Replay recorded Gemini replies, so demos are free, offline and repeatable.

Recordings are matched on content. Surrogate tokens differ for every claim, so they are numbered
by order of appearance first. A claim without a recording is never answered with another one's.
"""

import base64
import hashlib
import json
import re
import struct
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from claimguard.rag.embeddings import DIMENSIONS, Embedder, GeminiEmbedder, ProviderError

if TYPE_CHECKING:
    from claimguard.rag.adjudicator import ModelClient, ModelReply

_TOKEN = re.compile(r"\b([A-Z_]+)#[0-9A-F]{12}\b")
_PLACEHOLDER = re.compile(r"\b[A-Z_]+#\d+\b")


class Recordings:
    """A JSON file of embeddings and answers. It holds no claim text, only hashes of it."""

    def __init__(self, path: Path) -> None:
        self._path = path
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.embeddings: dict[str, str] = data.get("embeddings", {})
        self.answers: dict[str, dict[str, Any]] = data.get("answers", {})

    def save(self) -> None:
        data = {
            "note": "Real Gemini replies to synthetic claims. Made by scripts/record_demo.py.",
            "embeddings": self.embeddings,
            "answers": self.answers,
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )


class ReplayEmbedder:
    """Replays vectors. With `live` set, fetches and records the missing ones."""

    min_similarity = GeminiEmbedder.min_similarity

    def __init__(self, recordings: Recordings, model: str, live: Embedder | None = None) -> None:
        self._recordings = recordings
        self._live = live
        # The vectors are real, so an index built from them also works in live mode.
        self.model_name = model

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        keys = [_key("document", self.model_name, _words(text)) for text in texts]
        missing = [i for i, key in enumerate(keys) if key not in self._recordings.embeddings]
        if missing:
            if self._live is None:
                raise ProviderError("no_recording")
            vectors = await self._live.embed_documents([texts[i] for i in missing])
            for i, vector in zip(missing, vectors, strict=True):
                self._recordings.embeddings[keys[i]] = _pack(vector)
        return [_unpack(self._recordings.embeddings[key]) for key in keys]

    async def embed_query(self, text: str) -> list[float]:
        key = _key("query", self.model_name, _words(text))
        if key not in self._recordings.embeddings:
            if self._live is None:
                raise ProviderError("no_recording")
            self._recordings.embeddings[key] = _pack(await self._live.embed_query(text))
        return _unpack(self._recordings.embeddings[key])


class ReplayModel:
    """Replays answers. With `live` set, fetches and records the missing ones."""

    def __init__(
        self, recordings: Recordings, model: str, live: "ModelClient | None" = None
    ) -> None:
        self._recordings = recordings
        self._live = live
        self.model_name = model

    async def generate(self, system: str, payload: dict[str, Any]) -> "ModelReply":
        from claimguard.rag.adjudicator import ModelReply

        text, tokens = _number_tokens(json.dumps(payload, sort_keys=True))
        key = _key("answer", self.model_name, system, _words(text))
        if key not in self._recordings.answers:
            if self._live is None:
                raise ProviderError("no_recording")
            reply = await self._live.generate(system, payload)
            answer = reply.text
            for token, placeholder in tokens.items():
                answer = answer.replace(token, placeholder)
            self._recordings.answers[key] = {
                "text": answer,
                "model_version": reply.model_version,
                "recorded_on": datetime.now(UTC).date().isoformat(),
            }
            return reply
        recorded = self._recordings.answers[key]
        originals = {placeholder: token for token, placeholder in tokens.items()}
        return ModelReply(
            text=_PLACEHOLDER.sub(
                lambda m: originals.get(m.group(), m.group()), str(recorded["text"])
            ),
            # Shown in the API and audit trail, so a replay cannot pass for a live answer.
            model_version=f"{recorded['model_version']} (recorded {recorded['recorded_on']})",
            # Nothing was sent or billed this time.
            input_tokens=0,
            output_tokens=0,
        )


def _number_tokens(text: str) -> tuple[str, dict[str, str]]:
    tokens: dict[str, str] = {}

    def number(match: re.Match[str]) -> str:
        return tokens.setdefault(match.group(), f"{match.group(1)}#{len(tokens) + 1}")

    return _TOKEN.sub(number, text), tokens


def _words(text: str) -> str:
    """Ignore spacing and stray marks, which can vary slightly between OCR runs."""
    return " ".join(re.findall(r"[^\W_][\w.,:/#-]*", text))


def _key(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def _pack(vector: Sequence[float]) -> str:
    return base64.b64encode(struct.pack(f"<{DIMENSIONS}f", *vector)).decode()


def _unpack(packed: str) -> list[float]:
    return list(struct.unpack(f"<{DIMENSIONS}f", base64.b64decode(packed)))
