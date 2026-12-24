"""Serves the reviewer workbench and, in demo mode, its presets."""

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.types import Receive, Scope, Send

from claimguard.config import Settings

STATIC = Path(__file__).parent / "static"
FIXTURES = Path("fixtures")
# Only keys that are public anyway may ever reach a browser.
_PUBLIC_KEY_PREFIX = "dev-"
_HEADERS = {
    # The page may load nothing from, and send nothing to, any other host.
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",
}


class _WorkbenchFiles(StaticFiles):
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def send_with_headers(message: Any) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [
                    *message["headers"],
                    *((k.lower().encode(), v.encode()) for k, v in _HEADERS.items()),
                ]
            await send(message)

        await super().__call__(scope, receive, send_with_headers)


def mount_workbench(app: FastAPI, settings: Settings) -> None:
    demo = settings.demo_ui_role_switcher

    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers=_HEADERS)

    async def ui_config() -> JSONResponse:
        """What the workbench needs to start. Holds keys only in demo mode, and only public ones."""
        content: dict[str, Any] = {"demo": demo, "roles": [], "presets": []}
        if demo:
            keys = settings.auth_api_keys.get_secret_value() if settings.auth_api_keys else ""
            entries = [entry.strip().split(":", 2) for entry in keys.split(",") if entry.strip()]
            content["roles"] = [
                {"actor_id": actor, "role": role, "key": key}
                for actor, role, key in entries
                if key.startswith(_PUBLIC_KEY_PREFIX)
            ]
            content["presets"] = _presets()
        return JSONResponse(content, headers={"Cache-Control": "no-store"})

    async def sample_bill(name: str) -> FileResponse:
        """A synthetic bill for the new-claim form to upload. The workbench never displays it."""
        if not demo or name not in {preset.get("bill") for preset in _presets()}:
            raise HTTPException(404, "Not found")
        return FileResponse(FIXTURES / "bills" / name, headers=_HEADERS)

    app.get("/", include_in_schema=False)(index)
    app.get("/ui/config", include_in_schema=False)(ui_config)
    app.get("/ui/sample-bills/{name}", include_in_schema=False)(sample_bill)
    app.mount("/static", _WorkbenchFiles(directory=STATIC), name="static")


def _presets() -> list[dict[str, Any]]:
    path = FIXTURES / "demo" / "claims.json"
    if not path.exists():
        return []
    claims = json.loads(path.read_text(encoding="utf-8"))["claims"]
    return [{key: item.get(key) for key in ("id", "title", "claim", "bill")} for item in claims]
