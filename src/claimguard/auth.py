"""API-key authentication and role checks."""

import hashlib
import hmac
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

_MIN_KEY_LENGTH = 16
_bearer = HTTPBearer(auto_error=False)
_api_key = APIKeyHeader(name="X-API-Key", auto_error=False)


class Role(StrEnum):
    INTAKE = "intake"
    ADJUSTER = "adjuster"
    SIU_REVIEWER = "siu_reviewer"
    ADMIN = "admin"


@dataclass(frozen=True)
class Actor:
    actor_id: str
    role: Role

    @property
    def audit(self) -> dict[str, str]:
        return {"actor_id": self.actor_id, "actor_role": self.role.value}


ANONYMOUS = Actor("anonymous", Role.INTAKE)


class KeyRing:
    """Holds only hashes of the configured keys."""

    def __init__(self, actors: dict[str, Actor]) -> None:
        self._actors = actors

    @classmethod
    def parse(cls, setting: str) -> "KeyRing":
        """Parse "actor_id:role:key,..." and fail on anything malformed, without quoting it."""
        actors: dict[str, Actor] = {}
        for position, entry in enumerate(filter(None, map(str.strip, setting.split(","))), 1):
            parts = entry.split(":", 2)
            if len(parts) != 3 or not parts[0] or parts[1] not in list(Role):
                raise ValueError(f"AUTH_API_KEYS entry {position} is not actor_id:role:key")
            if len(parts[2]) < _MIN_KEY_LENGTH:
                raise ValueError(f"AUTH_API_KEYS entry {position}: key is under 16 characters")
            if _digest(parts[2]) in actors:
                raise ValueError(f"AUTH_API_KEYS entry {position} repeats a key")
            actors[_digest(parts[2])] = Actor(parts[0], Role(parts[1]))
        return cls(actors)

    def find(self, key: str) -> Actor | None:
        digest = _digest(key)
        found = None
        # Compare with every key in constant time, so timing reveals nothing.
        for known, actor in self._actors.items():
            if hmac.compare_digest(known, digest):
                found = actor
        return found


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


async def _identify(
    request: Request,
    bearer: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    api_key: Annotated[str | None, Depends(_api_key)],
) -> Actor | None:
    """Return the caller, or None if no credentials were sent. Bad credentials are refused."""
    if bearer is None and api_key is None and "Authorization" not in request.headers:
        return None
    key = bearer.credentials if bearer else api_key
    keyring: KeyRing = request.app.state.keyring
    actor = keyring.find(key) if key else None
    if actor is None:
        raise _unauthorized("Invalid API key")
    return actor


async def allow_intake(
    request: Request, actor: Annotated[Actor | None, Depends(_identify)]
) -> Actor:
    """Any role, or an anonymous intake caller while AUTH_ANONYMOUS_INTAKE is on."""
    if actor is None:
        if not request.app.state.settings.auth_anonymous_intake:
            raise _unauthorized("API key required")
        return ANONYMOUS
    return actor


def require_role(*roles: Role) -> Callable[..., Awaitable[Actor]]:
    async def check(actor: Annotated[Actor | None, Depends(_identify)]) -> Actor:
        if actor is None:
            raise _unauthorized("API key required")
        if actor.role not in roles:
            raise HTTPException(403, f"Requires role: {', '.join(roles)}")
        return actor

    return check


def _unauthorized(message: str) -> HTTPException:
    return HTTPException(401, message, headers={"WWW-Authenticate": "Bearer"})
