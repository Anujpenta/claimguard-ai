"""Local file storage for uploaded bills. These files contain raw PII."""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

# Detected from the file's leading bytes: names and declared types are caller-controlled.
_SIGNATURES = (
    (b"%PDF-", "application/pdf", "pdf"),
    (b"\x89PNG\r\n\x1a\n", "image/png", "png"),
    (b"\xff\xd8\xff", "image/jpeg", "jpg"),
)


class UnsupportedFileType(ValueError):
    pass


@dataclass(frozen=True)
class StoredFile:
    filename: str
    content_type: str
    sha256: str
    storage_uri: str


class AttachmentStorage:
    def __init__(self, root: Path) -> None:
        self._root = root.resolve()

    def save(self, claim_id: UUID, data: bytes) -> StoredFile:
        """Store data as {claim_id}/{sha256}.{ext}. Saving the same bytes again is harmless."""
        match = next((kind for kind in _SIGNATURES if data.startswith(kind[0])), None)
        if match is None:
            raise UnsupportedFileType("Only PDF, PNG and JPEG files are accepted")
        _, content_type, extension = match

        sha256 = hashlib.sha256(data).hexdigest()
        uri = f"{claim_id}/{sha256}.{extension}"
        target = self.path(uri)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Write then rename, so the worker can never read a partial file.
        partial = target.with_name(f".{uuid4()}.part")
        try:
            partial.write_bytes(data)
            os.replace(partial, target)
        finally:
            partial.unlink(missing_ok=True)
        return StoredFile(f"bill-{sha256[:12]}.{extension}", content_type, sha256, uri)

    def path(self, storage_uri: str) -> Path:
        path = (self._root / storage_uri).resolve()
        if not path.is_relative_to(self._root):
            raise ValueError("Storage path escapes STORAGE_ROOT")
        return path
