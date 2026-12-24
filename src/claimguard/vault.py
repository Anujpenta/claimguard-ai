"""Encryption and surrogate tokens for the PII vault."""

import base64
import hashlib
import hmac
import os
import re
from uuid import UUID

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

_VERSION = "v1"
_NONCE_BYTES = 12
_NAME_TYPES = {"CLAIMANT", "PERSON", "ADDRESS", "EMAIL", "RAW_TEXT"}


class Vault:
    def __init__(self, pepper: str) -> None:
        if len(pepper) < 32:
            raise ValueError("PII_VAULT_PEPPER must be at least 32 characters")
        self._cipher = AESGCM(_derive_key(pepper, f"claimguard/vault/encrypt/{_VERSION}"))
        self._mac_key = _derive_key(pepper, f"claimguard/vault/token/{_VERSION}")

    def value_hash(self, claim_id: UUID, entity_type: str, value: str) -> str:
        """Keyed hash that is stable within a claim and unlinkable between claims."""
        message = f"{claim_id}\0{_normalise(entity_type, value)}".encode()
        return hmac.new(self._mac_key, message, hashlib.sha256).hexdigest()

    def token(self, claim_id: UUID, entity_type: str, value: str) -> str:
        """Surrogate such as CLAIMANT#3F9A0C71B2E4.

        48 bits of the hash rather than a short counter: a counter would give unrelated
        claims identical tokens.
        """
        return f"{entity_type}#{self.value_hash(claim_id, entity_type, value)[:12].upper()}"

    def encrypt(self, plaintext: str, *, claim_id: UUID, scope: str, token: str) -> str:
        nonce = os.urandom(_NONCE_BYTES)
        sealed = self._cipher.encrypt(nonce, plaintext.encode(), _context(claim_id, scope, token))
        return f"{_VERSION}:{base64.b64encode(nonce + sealed).decode()}"

    def decrypt(self, stored: str, *, claim_id: UUID, scope: str, token: str) -> str:
        version, _, payload = stored.partition(":")
        if version != _VERSION:
            raise ValueError("Unsupported vault encryption version")
        raw = base64.b64decode(payload)
        return self._cipher.decrypt(
            raw[:_NONCE_BYTES], raw[_NONCE_BYTES:], _context(claim_id, scope, token)
        ).decode()


def _derive_key(pepper: str, purpose: str) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=purpose.encode()).derive(
        pepper.encode()
    )


def _context(claim_id: UUID, scope: str, token: str) -> bytes:
    """Bound to the ciphertext, so a value moved to another row fails to decrypt."""
    return f"{claim_id}|{scope}|{token}".encode()


def _normalise(entity_type: str, value: str) -> str:
    if entity_type in _NAME_TYPES:
        return " ".join(value.casefold().split())
    compact = re.sub(r"[\W_]", "", value).casefold()
    # Same number with or without a country code.
    return compact[-10:] if entity_type == "PHONE" else compact
