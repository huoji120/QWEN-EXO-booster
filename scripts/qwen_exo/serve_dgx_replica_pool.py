"""Loopback-only, single-process DGX replica frontend (no failover or replay).

All backends must use the same dynamic ApiKeyStore and model/profile. Preserve
this SQLite file AND the backend response stores across restarts; affinity does
not replicate backend state. Unknown legacy response IDs always use primary.
A cache key conflicting with an existing response owner is rejected, not moved.
Only GET /v1/models and POST /v1/{chat/completions,responses} are exposed. Request
bodies are bounded; successful response bodies are streamed with bounded ID
inspection, including nonstream JSON. No public control plane or metrics route.
Run exactly one frontend process. Backend URLs are immutable by ordinal in the
DB; --additional appends up to two replicas after primary/secondary. Once saved,
endpoints cannot be removed or reordered. Legacy two-owner DBs migrate atomically.

Readiness is a bounded, non-generative GET /v1/models using the already-authorized
request credential; results and concurrent probes are isolated by credential.
Probes time out after 750ms, are reused for 2s, and never follow redirects. Fresh
requests can use a ready replica without waiting for an unavailable peer. Pinned
chains/cache keys fail 503 when their owner is unavailable; nothing is replayed.
This is HTTP/catalog readiness, NOT a GPU/scheduler health proof: a live HTTP
process can return a catalog after a scheduler failure, and a backend can fail
after a positive probe (up to 2s cached). Conversely a slow/overloaded catalog or
backend credential-store lag can produce false negatives. No public health or
metrics endpoint is exposed; credentials/catalog bodies are never logged/persisted.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web

# Permit direct execution from the source checkout without importing GPU code.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from qwen_exo_booster.api_keys import ApiKeyStore, ApiKeyStoreError


ALLOWED = {
    ("GET", "/v1/models"),
    ("POST", "/v1/chat/completions"),
    ("POST", "/v1/responses"),
}
HOP_HEADERS = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "transfer-encoding", "upgrade", "content-length",
}
EVENT_TYPES = {"response.create", "response.created", "response.completed"}


def digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def loopback_url(value: str) -> str:
    parsed = urlsplit(value)
    if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1"
            or parsed.username is not None or parsed.password is not None
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
        raise argparse.ArgumentTypeError("backend must be http://127.0.0.1:PORT")
    try:
        port = parsed.port
    except ValueError as exc:
        raise argparse.ArgumentTypeError("invalid backend port") from exc
    if port is None or not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("backend requires an explicit valid port")
    return f"http://127.0.0.1:{port}"


class Affinity:
    def __init__(self, path: Path, backends: tuple[str, ...]):
        if not 2 <= len(backends) <= 4 or len(set(backends)) != len(backends):
            raise ValueError("configure two to four distinct backends")
        self.backend_count = len(backends)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        try:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("PRAGMA foreign_keys=ON")
            # DDL and endpoint validation belong to the same write transaction:
            # a failed append/migration must not partially relabel durable owners.
            self.db.execute("BEGIN IMMEDIATE")
            with self.db:
                version = self.db.execute("PRAGMA user_version").fetchone()[0]
                if version not in (0, 1):
                    raise ValueError("unsupported affinity DB schema")
                tables = {row[0] for row in self.db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )}
                self.db.execute("""
                    CREATE TABLE IF NOT EXISTS backend_endpoints (
                        ordinal INTEGER PRIMARY KEY CHECK(ordinal BETWEEN 0 AND 3),
                        url TEXT NOT NULL UNIQUE
                    )
                """)
                self.db.execute("CREATE TABLE IF NOT EXISTS draining (ordinal INTEGER PRIMARY KEY REFERENCES backend_endpoints(ordinal))")
                saved = self.db.execute(
                    "SELECT ordinal, url FROM backend_endpoints ORDER BY ordinal"
                ).fetchall()
                if version == 0 and "configuration" in tables:
                    legacy = dict(self.db.execute("SELECT name, value FROM configuration"))
                    if set(legacy) != {"primary", "secondary"} or saved:
                        raise ValueError("invalid legacy backend configuration")
                    saved = list(enumerate((legacy["primary"], legacy["secondary"])))
                elif not saved and "ownership" in tables:
                    raise ValueError("affinity DB has no durable backend configuration")
                if (len(saved) > len(backends)
                        or saved != list(enumerate(backends[:len(saved)]))):
                    raise ValueError("backend identity differs from durable affinity DB; append only")
                self.db.executemany(
                    "INSERT OR IGNORE INTO backend_endpoints VALUES (?,?)",
                    enumerate(backends),
                )
                if version == 0:
                    self.db.execute("""
                        CREATE TABLE ownership_next (
                            identity TEXT NOT NULL, kind TEXT NOT NULL, value TEXT NOT NULL,
                            backend INTEGER NOT NULL CHECK(backend BETWEEN 0 AND 3)
                                REFERENCES backend_endpoints(ordinal),
                            PRIMARY KEY(identity, kind, value)
                        )
                    """)
                    if "ownership" in tables:
                        # Copy stored digests and identities verbatim, never rehash.
                        self.db.execute("""
                            INSERT INTO ownership_next (identity, kind, value, backend)
                            SELECT identity, kind, value, backend FROM ownership
                        """)
                        self.db.execute("DROP TABLE ownership")
                    self.db.execute("ALTER TABLE ownership_next RENAME TO ownership")
                    if "configuration" in tables:
                        self.db.execute("DROP TABLE configuration")
                    self.db.execute("PRAGMA user_version=1")
        except BaseException:
            self.db.close()
            raise

    def owner(self, identity: str, kind: str, value: str) -> int | None:
        row = self.db.execute(
            "SELECT backend FROM ownership WHERE identity=? AND kind=? AND value=?",
            (identity, kind, digest(value)),
        ).fetchone()
        return None if row is None else row[0]

    def bind(self, identity: str, kind: str, value: str, backend: int) -> None:
        old = self.owner(identity, kind, value)
        if old is not None and old != backend:
            raise ValueError("conflicting affinity")
        self.db.execute(
            "INSERT INTO ownership VALUES (?,?,?,?) "
            "ON CONFLICT(identity, kind, value) DO NOTHING",
            (identity, kind, digest(value), backend),
        )

    def pinned(self, identity: str, previous: str | None, cache: str | None) -> int | None:
        previous_owner = self.owner(identity, "response", previous) if previous else None
        cache_owner = self.owner(identity, "cache", cache) if cache else None
        # A legacy ID is a primary-owned chain, not a free scheduling hint.
        if previous and previous_owner is None:
            previous_owner = 0
        if (previous_owner is not None and cache_owner is not None
                and previous_owner != cache_owner):
            raise ValueError("previous response and cache key have different owners")
        return previous_owner if previous_owner is not None else cache_owner

    def draining(self):
        """Node-local operator control; never discard affinity during a rolling restart."""
        return {row[0] for row in self.db.execute("SELECT ordinal FROM draining")}

    def select(self, identity: str, previous: str | None, cache: str | None,
               inflight: list[int], healthy: tuple[bool, ...]) -> int:
        # Re-read after asynchronous readiness checks. Selection, availability
        # validation and binding never yield, and commit in the same transaction.
        with self.db:
            blocked = self.draining()
            selected = self.pinned(identity, previous, cache)
            if selected is None:
                candidates = [index for index in range(self.backend_count) if healthy[index] and index not in blocked]
                if not candidates:
                    raise BackendUnavailable
                selected = min(candidates, key=inflight.__getitem__)
            elif not healthy[selected] or selected in blocked:
                raise BackendUnavailable
            if previous:
                self.bind(identity, "response", previous, selected)
            if cache:
                self.bind(identity, "cache", cache, selected)
            return selected

    def remember(self, identity: str, response_id: str, backend: int) -> None:
        with self.db:
            self.bind(identity, "response", response_id, backend)


class IdObserver:
    """Tiny bounded JSON lexer: inspect only top-level type/id and response.id.

    Large strings (including completed output) are skipped rather than retained.
    This observes trusted backend JSON; it does not replace backend validation.
    """
    def __init__(self, remember, *, event: bool):
        self.remember = remember
        self.event = event
        self.stack: list[list] = []
        self.in_string = False
        self.escaped = False
        self.token: bytearray | None = None
        self.token_path = None
        self.is_key = False
        self.scalar = False
        self.event_type = None
        self.response_id = None
        self.saved = False

    def path(self):
        if not self.stack:
            return ()
        kind, path, key = self.stack[-1]
        return path + ((key if kind == "object" else None),)

    def notify(self):
        if (not self.saved and self.response_id
                and (not self.event or self.event_type in EVENT_TYPES)):
            self.remember(self.response_id)
            self.saved = True

    def feed(self, data: bytes):
        for char in data:
            if self.in_string:
                if self.token is not None:
                    self.token.append(char)
                    if len(self.token) > 4096:
                        raise ValueError("affinity identifier exceeds inspection limit")
                if self.escaped:
                    self.escaped = False
                elif char == 92:
                    self.escaped = True
                elif char == 34:
                    self.in_string = False
                    if self.token is not None:
                        value = json.loads(self.token)
                        if self.is_key:
                            self.stack[-1][2] = value
                        elif self.token_path == ("type",):
                            self.event_type = value
                        elif self.token_path in (("response", "id"), ("id",)):
                            self.response_id = value
                        self.notify()
                    self.token = None
                continue
            if self.scalar:
                if char not in b",]} \t\r\n":
                    continue
                self.scalar = False
            if char in b" \t\r\n:":
                continue
            if char == 34:
                self.in_string = True
                self.is_key = bool(self.stack and self.stack[-1][0] == "object"
                                   and self.stack[-1][2] is None)
                self.token_path = self.path()
                wanted = self.is_key or self.token_path in (
                    ("type",), ("response", "id"), ("id",)
                )
                self.token = bytearray(b'"') if wanted else None
            elif char in (123, 91):
                if len(self.stack) >= 128:
                    raise ValueError("backend JSON nesting exceeds inspection limit")
                self.stack.append(["object" if char == 123 else "array", self.path(), None])
            elif char in (125, 93):
                if self.stack:
                    self.stack.pop()
            elif char == 44:
                if self.stack and self.stack[-1][0] == "object":
                    self.stack[-1][2] = None
            else:
                self.scalar = True


class EventObserver:
    """Incrementally process SSE data lines without retaining an entire event."""
    def __init__(self, remember):
        self.remember = remember
        self.json = IdObserver(remember, event=True)
        self.prefix = bytearray()
        self.mode = "prefix"
        self.had_data = False
        self.skip_lf = False

    def feed(self, data: bytes):
        start = 0
        # Split on either newline convention; fragments of arbitrarily long
        # data lines are fed straight into the bounded JSON lexer.
        for index, char in enumerate(data):
            if char not in (10, 13):
                continue
            self.fragment(data[start:index])
            if char == 10 and self.skip_lf:
                self.skip_lf = False
            else:
                self.end_line()
                self.skip_lf = char == 13
            start = index + 1
        self.fragment(data[start:])

    def fragment(self, data: bytes):
        if not data:
            return
        self.skip_lf = False
        if self.mode == "prefix":
            while data and self.mode == "prefix":
                self.prefix.append(data[0])
                data = data[1:]
                if self.prefix == b"data:":
                    self.mode = "space"
                    if self.had_data:
                        self.json.feed(b"\n")
                    self.had_data = True
                elif not b"data:".startswith(self.prefix):
                    self.mode = "ignore"
        if self.mode == "space" and data:
            if data.startswith(b" "):
                data = data[1:]
            self.mode = "data"
        if self.mode == "data":
            self.json.feed(data)

    def end_line(self):
        if not self.prefix and self.mode == "prefix":
            self.json = IdObserver(self.remember, event=True)
            self.had_data = False
        self.prefix.clear()
        self.mode = "prefix"


class BackendUnavailable(Exception):
    pass


@dataclass
class Probe:
    healthy: bool = False
    checked_at: float = float("-inf")
    task: asyncio.Task | None = None


class Readiness:
    INTERVAL = 2.0
    TIMEOUT = 0.75
    MAX_ENTRIES = 256
    MAX_BODY = 64 * 1024

    def __init__(self, urls: tuple[str, ...]):
        self.urls = urls
        self.entries: OrderedDict[tuple[str, int], Probe] = OrderedDict()

    def snapshot(self, authorization: str) -> tuple[bool, ...]:
        key = digest(authorization)
        now = time.monotonic()
        return tuple(bool((entry := self.entries.get((key, index)))
                          and entry.healthy and now - entry.checked_at < self.INTERVAL)
                     for index in range(len(self.urls)))

    async def probe(self, session, authorization: str, index: int, entry: Probe):
        healthy = False
        try:
            # Only this inbound request's validated credential is sent, with no
            # cookies, redirects, forwarded headers or generation request body.
            async with session.get(
                self.urls[index] + "/v1/models",
                headers={"Authorization": authorization, "Accept-Encoding": "identity"},
                allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=self.TIMEOUT),
            ) as response:
                if (response.status == 200 and response.content_type == "application/json"
                        and response.headers.get("Content-Encoding", "identity") == "identity"):
                    body = bytearray()
                    async for chunk in response.content.iter_chunked(8192):
                        body.extend(chunk)
                        if len(body) > self.MAX_BODY:
                            break
                    else:
                        payload = json.loads(body)
                        models = payload.get("data") if isinstance(payload, dict) else None
                        healthy = (isinstance(models, list) and bool(models)
                                   and all(isinstance(model, dict)
                                           and isinstance(model.get("id"), str)
                                           and bool(model["id"]) for model in models))
        except (aiohttp.ClientError, TimeoutError, OSError, ValueError, RecursionError):
            pass
        finally:
            entry.healthy = healthy
            entry.checked_at = time.monotonic()

    async def available(self, session, authorization: str,
                        pinned: int | None, inflight=None, blocked=()) -> tuple[bool, ...]:
        wanted = [i for i in ((pinned,) if pinned is not None else range(len(self.urls))) if i not in blocked]
        key = digest(authorization)
        pending = set()
        for index in wanted:
            entry = self.entries.get((key, index))
            if entry is None:
                if len(self.entries) >= self.MAX_ENTRIES:
                    # Never evict an in-flight probe: doing so breaks coalescing.
                    victim = next((item for item, value in self.entries.items()
                                   if value.task is None or value.task.done()), None)
                    if victim is None:
                        continue  # Saturation fails closed, without unbounded work.
                    del self.entries[victim]
                entry = self.entries[(key, index)] = Probe()
            self.entries.move_to_end((key, index))
            if entry.task is not None and not entry.task.done():
                pending.add(entry.task)
            elif time.monotonic() - entry.checked_at >= self.INTERVAL:
                entry.task = asyncio.create_task(self.probe(session, authorization, index, entry))
                pending.add(entry.task)
        while True:
            healthy = self.snapshot(authorization)
            if not pending or any(healthy[index] and (inflight is None or inflight[index] < 4)
                                  for index in wanted):
                return healthy
            # Cancellation of one waiter must not cancel a shared probe. Leave
            # the other bounded probes running once a healthy candidate is known.
            _, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)

    def unavailable(self, authorization: str, index: int):
        entry = self.entries.get((digest(authorization), index))
        if entry is not None:
            if entry.task is not None and not entry.task.done():
                entry.task.cancel()
            entry.healthy = False
            entry.checked_at = time.monotonic()

    async def close(self):
        tasks = [entry.task for entry in self.entries.values()
                 if entry.task is not None and not entry.task.done()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.entries.clear()


@dataclass
class Pool:
    urls: tuple[str, ...]
    keys: ApiKeyStore
    affinity: Affinity
    inflight: list[int]
    session: aiohttp.ClientSession | None = None
    readiness: Readiness | None = None
    slots: tuple | None = None


def failure(status: int, message: str):
    return web.json_response({"error": {"type": "replica_pool_error", "message": message}},
                             status=status)


def affinity_field(payload: dict, name: str) -> str | None:
    value = payload.get(name)
    if value is None:
        return None
    if not isinstance(value, str) or not value or len(value.encode("utf-8")) > 1024:
        raise ValueError(f"{name} must be a nonempty string of at most 1024 UTF-8 bytes")
    return value


async def forward(request: web.Request):
    pool = request.app["pool"]
    path = request.rel_url.raw_path
    if (request.method, path) not in ALLOWED or request.query_string:
        return failure(404, "Not found")
    try:
        identity = pool.keys.resolve_authorization(request.headers.get("Authorization"))
    except (ApiKeyStoreError, OSError):
        return failure(503, "Authentication registry unavailable")
    if identity is None:
        return failure(401, "Invalid API key")
    identity_hash = digest(identity["id"])
    body = b""
    previous = cache = None
    if request.method == "POST":
        try:
            body = await request.read()
            payload = json.loads(body)
            if not isinstance(payload, dict):
                raise ValueError("request must be a JSON object")
            cache = affinity_field(payload, "prompt_cache_key")
            if path == "/v1/responses":
                previous = affinity_field(payload, "previous_response_id")
        except (ValueError, UnicodeError) as exc:
            return failure(400, str(exc) if not isinstance(exc, json.JSONDecodeError)
                           else "Invalid JSON request")
    authorization = request.headers["Authorization"]
    try:
        pinned = pool.affinity.pinned(identity_hash, previous, cache)
        healthy = await pool.readiness.available(pool.session, authorization, pinned, pool.inflight,
                                                 pool.affinity.draining())
        selected = pool.affinity.select(identity_hash, previous, cache, pool.inflight, healthy)
    except BackendUnavailable:
        return failure(503, "Required replica is unavailable; request was not submitted")
    except ValueError:
        return failure(409, "Previous response and prompt cache key have conflicting ownership")
    except sqlite3.Error:
        return failure(503, "Affinity storage unavailable")
    if pool.inflight[selected] >= 8:
        return failure(429, "Replica queue is full; request was not submitted")
    pool.inflight[selected] += 1
    downstream = None
    acquired = False
    try:
        # Four generation slots per configured server. Queue before POST;
        # never retry a rejected or partially submitted backend request.
        try:
            await asyncio.wait_for(pool.slots[selected].acquire(), timeout=30)
        except TimeoutError:
            return failure(429, "Replica queue deadline exceeded; request was not submitted")
        acquired = True
        headers = {name: request.headers[name] for name in
                   ("Authorization", "Content-Type", "Accept") if name in request.headers}
        headers["Accept-Encoding"] = "identity"
        # No redirects, retries, environment proxies, or client-selected URLs.
        async with pool.session.request(request.method, pool.urls[selected] + path,
                                        data=body if request.method == "POST" else None,
                                        headers=headers, allow_redirects=False) as upstream:
            if 300 <= upstream.status < 400:
                return failure(502, "Backend redirect refused")
            observe = path == "/v1/responses" and 200 <= upstream.status < 300
            if observe and upstream.headers.get("Content-Encoding", "identity") != "identity":
                return failure(502, "Compressed response inspection is unsupported")
            removed = HOP_HEADERS | {
                part.strip().lower() for part in upstream.headers.get("Connection", "").split(",")
            }
            outgoing = [(name, value) for name, value in upstream.headers.items()
                        if name.lower() not in removed]
            downstream = web.StreamResponse(status=upstream.status, headers=outgoing)
            observer = None
            if observe:
                def remember(response_id):
                    pool.affinity.remember(identity_hash, response_id, selected)
                if upstream.content_type == "text/event-stream":
                    observer = EventObserver(remember)
                elif upstream.content_type == "application/json":
                    observer = IdObserver(remember, event=False)
                else:
                    return failure(502, "Unsupported Responses media type")
            await downstream.prepare(request)
            async for chunk in upstream.content.iter_chunked(65536):
                # Commit IDs before their bytes become visible to a continuation.
                if observer is not None:
                    observer.feed(chunk)
                await downstream.write(chunk)
            await downstream.write_eof()
            return downstream
    except (aiohttp.ClientError, TimeoutError, OSError, sqlite3.Error, ValueError) as exc:
        if isinstance(exc, (aiohttp.ClientError, TimeoutError)):
            # Downstream disconnects (plain OSError) are not backend failures.
            pool.readiness.unavailable(authorization, selected)
        if downstream is not None and downstream.prepared:
            # Never manufacture a terminal event or hide upstream truncation.
            if request.transport is not None:
                request.transport.abort()
            return downstream
        return failure(502, "Backend request failed; request was not retried")
    finally:
        # Handler cancellation unwinds the upstream context and closes its socket.
        pool.inflight[selected] -= 1
        if acquired:
            pool.slots[selected].release()


def create_app(*, primary: str, secondary: str, api_key_store: Path,
               affinity_db: Path, additional: tuple[str, ...] = (),
               max_request_bytes: int = 64 * 1024 * 1024):
    urls = tuple(loopback_url(url) for url in (primary, secondary, *additional))
    if not 2 <= len(urls) <= 4 or len(set(urls)) != len(urls):
        raise ValueError("configure two to four distinct backends")
    app = web.Application(client_max_size=max_request_bytes)
    app["pool"] = Pool(urls, ApiKeyStore(api_key_store), Affinity(affinity_db, urls), [0] * len(urls))
    app["pool"].readiness = Readiness(urls)
    app["pool"].slots = tuple(asyncio.Semaphore(4) for _ in urls)

    async def lifetime(application):
        pool = application["pool"]
        # No pooled sockets or cross-request cookies/credentials.
        connector = aiohttp.TCPConnector(force_close=True, limit=0)
        async with aiohttp.ClientSession(
            connector=connector, trust_env=False, auto_decompress=False,
            cookie_jar=aiohttp.DummyCookieJar(),
            timeout=aiohttp.ClientTimeout(total=None, connect=10, sock_connect=10),
        ) as session:
            # aiohttp 3.10+ otherwise retries idempotent requests once after
            # a disconnected server; older versions have no such retry path.
            session._retry_connection = False
            pool.session = session
            try:
                yield
            finally:
                await pool.readiness.close()
                pool.affinity.db.close()

    app.cleanup_ctx.append(lifetime)
    app.router.add_route("*", "/{path:.*}", forward)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=30082)
    parser.add_argument("--primary", type=loopback_url, required=True)
    parser.add_argument("--secondary", type=loopback_url, required=True)
    parser.add_argument("--additional", type=loopback_url, action="append", default=[],
                        help="append a replica in durable ordinal order (repeat up to twice)")
    parser.add_argument("--api-key-store", type=Path, required=True)
    parser.add_argument("--affinity-db", type=Path, required=True)
    parser.add_argument("--max-request-bytes", type=int, default=64 * 1024 * 1024)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.max_request_bytes <= 0:
        parser.error("port and request limit must be positive and valid")
    if len(args.additional) > 2:
        parser.error("at most two --additional replicas are supported (four total)")
    if any(urlsplit(url).port == args.port
           for url in (args.primary, args.secondary, *args.additional)):
        parser.error("frontend cannot point to itself")
    app = create_app(primary=args.primary, secondary=args.secondary,
                     additional=tuple(args.additional),
                     api_key_store=args.api_key_store, affinity_db=args.affinity_db,
                     max_request_bytes=args.max_request_bytes)
    # No access logger: URLs/credentials/prompts never enter router request logs.
    web.run_app(app, host="127.0.0.1", port=args.port, access_log=None,
                print=None, handler_cancellation=True)


if __name__ == "__main__":
    main()
