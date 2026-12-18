"""OmniDive trial-key registry and operator CLI (run ``python -m skydive.trial_keys``)."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import sys
from collections.abc import Callable
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)
KEYS_URI = os.getenv("SKYDIVE_TRIAL_KEYS_URI", "")
_KEY = re.compile(r"omd-[A-Za-z0-9_-]{16,128}", re.ASCII)
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_. -]{0,63}", re.ASCII)
_KEYSET_LIMIT = 1024 * 1024
# Only the platform-authenticated Dexathlon harness may omit a trial key.
# These routes must never be exposed on the public edge.
INTERNAL_PATH_PREFIXES = ("/dexathlon/",)


def make_s3_client(workers: int = 4):
    import boto3
    from botocore.config import Config

    endpoint = os.getenv("AWS_ENDPOINT_URL") or None
    host = urlsplit(endpoint).hostname if endpoint else None
    style = os.getenv("SKYDIVE_S3_ADDRESSING_STYLE", "auto")
    return boto3.client(
        "s3", endpoint_url=endpoint,
        config=Config(s3={"addressing_style": style}, read_timeout=30, connect_timeout=5,
                      max_pool_connections=max(10, workers * 2)),
    )


@dataclass(frozen=True)
class TrialKey:
    digest: bytes = field(repr=False)
    name: str
    expires: datetime
    max_sessions: int


def _time(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("timestamps must include a time zone")
    return result


def _digest(key: str) -> bytes:
    return hashlib.sha256(key.encode("ascii")).digest()


def parse_keys(data: object) -> dict[bytes, TrialKey]:
    if not isinstance(data, list):
        raise ValueError("trial keys file must contain a JSON array")
    registry = {}
    for i, entry in enumerate(data):
        try:
            key, name, cap = entry["key"], entry["name"], entry["max_sessions"]
            if not _KEY.fullmatch(key) or not _NAME.fullmatch(name) or type(cap) is not int or not 1 <= cap <= 100:
                raise ValueError
            created, expires = _time(entry["created"]), _time(entry["expires"])
            if expires <= created:
                raise ValueError
            digest = _digest(key)
            if digest in registry:
                raise ValueError
        except (ValueError, TypeError, KeyError, AttributeError):
            # Do not include the bad entry or parser exception (can contain a key).
            raise ValueError(f"invalid or duplicate trial key entry at index {i}") from None
        registry[digest] = TrialKey(digest, name, expires, cap)
    return registry


def _bucket_key(uri: str) -> tuple[str, str]:
    url = urlsplit(uri)
    if url.scheme != "s3" or not url.netloc or not url.path.strip("/"):
        raise ValueError("keyset URI must be an S3 URI (bucket/key)")
    return url.netloc, url.path.lstrip("/")


def _read(s3, uri: str) -> tuple[list, str]:
    bucket, key = _bucket_key(uri)
    obj = s3.get_object(Bucket=bucket, Key=key)
    with closing(obj["Body"]) as body:
        raw = body.read(_KEYSET_LIMIT + 1)
    if len(raw) > _KEYSET_LIMIT:
        raise ValueError("trial keys file is too large")
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError("trial keys file contains invalid JSON") from None
    parse_keys(value)
    return value, obj["ETag"]


class TrialKeys:
    def __init__(self, load: Callable[[], list], *, refresh_s: float = 60) -> None:
        self.load = load
        self.refresh_s = refresh_s
        self.keys: dict[bytes, TrialKey] = {}

    @classmethod
    def from_s3(cls) -> TrialKeys:
        uri = os.getenv("SKYDIVE_TRIAL_KEYS_URI", KEYS_URI)

        def load() -> list:
            with closing(make_s3_client()) as s3:
                return _read(s3, uri)[0]

        return cls(load)

    def current(self, digest: bytes) -> TrialKey | None:
        key = self.keys.get(digest)
        if key is not None and key.expires > datetime.now(timezone.utc):
            return key
        return None

    def lookup(self, supplied: str | None) -> TrialKey | None:
        if supplied and _KEY.fullmatch(supplied):
            return self.current(_digest(supplied))
        return None

    async def reload(self) -> None:
        keys = await asyncio.to_thread(self.load)
        self.keys = parse_keys(keys)
        logger.info("Loaded %d OmniDive trial-key entries", len(self.keys))

    async def _refresh(self) -> None:
        while True:
            await asyncio.sleep(self.refresh_s)
            try:
                await self.reload()
            except Exception as exc:
                # Existing leases still expire on schedule; keep the prior good snapshot.
                logger.warning("OmniDive trial-key refresh failed (%s)", type(exc).__name__)

    @asynccontextmanager
    async def lifespan(self):
        await self.reload()  # fail closed if the first snapshot is unavailable or invalid
        task = asyncio.create_task(self._refresh(), name="omnidive-trial-keys")
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def install_auth(api) -> None:
    """Apply ASGI auth to both HTTP and websocket scopes without wrapping response bodies."""
    from starlette.datastructures import Headers, MutableHeaders, QueryParams
    from starlette.middleware.cors import CORSMiddleware
    from starlette.responses import JSONResponse

    origins = [o.strip() for o in os.getenv("OMNIDIVE_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",") if o.strip()]
    health_paths = {"/-/healthz", "/health", "/healthz", "/ready", "/readyz"}

    def bearer(value: str | None) -> str | None:
        parts = (value or "").split()
        return parts[1] if len(parts) == 2 and parts[0].lower() == "bearer" else None

    class Auth:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            kind = scope["type"]
            if kind not in {"http", "websocket"}:
                await self.app(scope, receive, send)
                return
            path = scope["path"]
            root = scope.get("root_path", "").rstrip("/")
            if root and path.startswith(root + "/"):
                path = path[len(root):]
            if kind == "http" and path in health_paths:
                await self.app(scope, receive, send)
                return
            headers = Headers(scope=scope)
            if kind == "websocket" and "origin" in headers and headers["origin"] not in origins:
                await send({"type": "websocket.close", "code": 1008})
                return
            if path.startswith(INTERNAL_PATH_PREFIXES) and bearer(headers.get("authorization")):
                logger.info("OmniDive internal-call path=%s", path)
                await self.app(scope, receive, send)
                return
            registry = scope["app"].state.trial_keys
            candidates = (
                bearer(headers.get("x-client-authorization")),
                headers.get("x-omnidive-key"), headers.get("x-skydive-key"),
                bearer(headers.get("authorization")),  # only a registered trial key matches
                QueryParams(scope.get("query_string", b"")).get("key") if kind == "websocket" else None,
            )
            trial = next((key for supplied in candidates if (key := registry.lookup(supplied)) is not None), None)
            if trial is None:
                if kind == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    reply = JSONResponse({"error": {"message": "Missing or invalid OmniDive trial key"}},
                                         status_code=401, headers={"WWW-Authenticate": "Bearer"})
                    await reply(scope, receive, send)
                return
            scope.setdefault("state", {})["trial_key"] = trial
            if kind == "websocket" or scope["method"] != "POST" or not path.endswith("/input"):
                logger.info("OmniDive authenticated key name=%s", trial.name)
            await self.app(scope, receive, send)

    class VaryOrigin:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            async def vary(message):
                if message["type"] == "http.response.start":
                    headers = MutableHeaders(scope=message)
                    if "origin" not in {v.strip().lower() for v in headers.get("vary", "").split(",")}:
                        headers.add_vary_header("Origin")
                await send(message)

            await self.app(scope, receive, vary)

    api.add_middleware(Auth)
    api.add_middleware(
        CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "X-Client-Authorization", "X-OmniDive-Key", "X-SkyDive-Key",
                       "Content-Type", "Last-Event-ID", "X-Dexathlon-Session", "X-Dexathlon-World", "X-Dexathlon-Mode"],
        expose_headers=["Retry-After", "X-Request-ID"],
    )
    api.add_middleware(VaryOrigin)


def _mutate(s3, uri: str, *, add: dict | None = None, revoke: str | None = None) -> int:
    from botocore.exceptions import ClientError

    bucket, key = _bucket_key(uri)
    # A conflicting ETag is deliberately surfaced: don't overwrite another operator's edit.
    try:
        entries, etag = _read(s3, uri)
        condition = {"IfMatch": etag}
    except ClientError as exc:
        if add is None or exc.response["Error"]["Code"] not in {"NoSuchKey", "404", "NotFound"}:
            raise
        entries, condition = [], {"IfNoneMatch": "*"}
    if add is not None:
        entries.append(add)
        count = 1
    else:
        retained = [entry for entry in entries if entry["name"] != revoke]
        count = len(entries) - len(retained)
        if not count:
            return 0
        entries = retained
    parse_keys(entries)
    s3.put_object(Bucket=bucket, Key=key, ContentType="application/json",
                  Body=(json.dumps(entries, indent=2) + "\n").encode(), **condition)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Mint or revoke OmniDive trial keys in S3")
    parser.add_argument("--uri", default=os.getenv("SKYDIVE_TRIAL_KEYS_URI", KEYS_URI))
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", help="mint a new key and save it to a new private file")
    add.add_argument("name")
    add.add_argument("--days", type=int, default=7)
    add.add_argument("--max-sessions", type=int, default=2)
    add.add_argument("--save-key", type=Path, required=True)
    revoke = commands.add_parser("revoke", help="revoke all keys with this name")
    revoke.add_argument("name")
    args = parser.parse_args()
    if not _NAME.fullmatch(args.name):
        parser.error("name must be 1–64 ASCII letters, digits, spaces, ., _, or -")
    try:
        with closing(make_s3_client()) as s3:
            if args.command == "revoke":
                print(f"Revoked {_mutate(s3, args.uri, revoke=args.name)} key(s) for {args.name}")
                return
            if not (1 <= args.days <= 365 and 1 <= args.max_sessions <= 100):
                parser.error("days must be 1–365 and max-sessions must be 1–100")
            now = datetime.now(timezone.utc)
            key = "omd-" + secrets.token_urlsafe(32)
            item = {"key": key, "name": args.name, "created": now.isoformat(),
                    "expires": (now + timedelta(days=args.days)).isoformat(), "max_sessions": args.max_sessions}
            # Persist locally before publishing. Keep the private file on ambiguous upload failure.
            fd = os.open(args.save_key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="ascii") as out:
                out.write(key + "\n")
            _mutate(s3, args.uri, add=item)
            print(f"Minted a trial key for {args.name}; saved to {args.save_key}")
    except Exception as exc:
        print(f"Trial key operation failed ({type(exc).__name__}); check S3 access and object version before retrying.", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
