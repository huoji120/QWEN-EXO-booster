from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
import importlib.util
from pathlib import Path
import sqlite3
import sys

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest


_SOURCE = Path(__file__).resolve().parents[3] / "scripts/qwen_exo/serve_dgx_replica_pool.py"
_SPEC = importlib.util.spec_from_file_location("dgx_replica_pool_under_test", _SOURCE)
pool_module = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = pool_module
_SPEC.loader.exec_module(pool_module)


class Backend:
    def __init__(self, index):
        self.index = index
        self.status = 200
        self.catalog = {"data": [{"id": "model"}]}
        self.catalog_headers = {}
        self.block = None
        self.probes = []
        self.submissions = []
        self.generation_status = 200
        self.terminal = "response.completed"

    async def models(self, request):
        self.probes.append(request.headers.get("Authorization"))
        assert not await request.read()
        if self.block is not None:
            await self.block.wait()
        return web.json_response(self.catalog, status=self.status, headers=self.catalog_headers)

    async def responses(self, request):
        self.submissions.append((request.headers.get("Authorization"), await request.json()))
        if self.generation_status != 200:
            return web.json_response({"error": "scheduler unavailable"}, status=self.generation_status)
        body = (f'data: {{"type":"response.created","response":{{"id":"resp-{self.index}"}}}}\n\n'
                f'data: {{"type":"{self.terminal}","response":{{"id":"resp-{self.index}"}}}}\n\n')
        return web.Response(text=body, content_type="text/event-stream")


@asynccontextmanager
async def running_pool(tmp_path, count=2):
    async with AsyncExitStack() as stack:
        backends = [Backend(index) for index in range(count)]
        urls = []
        for backend in backends:
            app = web.Application()
            app.router.add_get("/v1/models", backend.models)
            app.router.add_post("/v1/responses", backend.responses)
            server = await stack.enter_async_context(TestServer(app, host="127.0.0.1"))
            urls.append(str(server.make_url("/")).rstrip("/"))
        key_path = tmp_path / "keys.json"
        store = pool_module.ApiKeyStore(key_path)
        credentials = ["Bearer " + store.create(name)["token"] for name in ("one", "two")]
        app = pool_module.create_app(primary=urls[0], secondary=urls[1], additional=tuple(urls[2:]),
                                     api_key_store=key_path, affinity_db=tmp_path / "affinity.sqlite")
        client = await stack.enter_async_context(TestClient(TestServer(app, host="127.0.0.1")))
        try:
            yield client, app["pool"], backends, credentials
        finally:
            for backend in backends:
                if backend.block is not None:
                    backend.block.set()


def test_affinity_health_and_transaction_consistency(tmp_path):
    affinity = pool_module.Affinity(tmp_path / "affinity.sqlite", ("one", "two"))
    try:
        assert affinity.select("a", None, "cache", [0, 0], (False, True)) == 1
        # A concurrent request may bind this cache while a probe is in progress.
        # Re-reading inside select must reject rather than overwrite/re-route it.
        with pytest.raises(pool_module.BackendUnavailable):
            affinity.select("a", None, "cache", [0, 0], (True, False))
        # Unknown legacy IDs are primary-owned, so this is a conflict even if
        # primary is unavailable; ownership errors keep their original meaning.
        with pytest.raises(ValueError):
            affinity.select("a", "new-legacy", "cache", [0, 0], (False, True))
        assert affinity.owner("a", "response", "new-legacy") is None
    finally:
        affinity.db.close()


def test_known_down_affinity_does_not_bind_or_move(tmp_path):
    affinity = pool_module.Affinity(tmp_path / "affinity.sqlite", ("one", "two"))
    try:
        affinity.remember("a", "previous", 1)
        for previous, cache in (("previous", "new"), ("legacy", "legacy-cache")):
            healthy = (True, False) if previous == "previous" else (False, True)
            with pytest.raises(pool_module.BackendUnavailable):
                affinity.select("a", previous, cache, [0, 0], healthy)
            assert affinity.owner("a", "cache", cache) is None
        assert affinity.select("a", None, "cache", [0, 0], (False, True)) == 1
        with pytest.raises(pool_module.BackendUnavailable):
            affinity.select("a", None, "cache", [0, 0], (True, False))
        assert affinity.owner("a", "cache", "cache") == 1
        # Same cache strings are independently owned for different users.
        assert affinity.select("b", None, "cache", [0, 0], (True, False)) == 0
    finally:
        affinity.db.close()


def test_probes_coalesce_and_do_not_reuse_other_credentials(tmp_path):
    async def exercise():
        async with running_pool(tmp_path) as (_, pool, backends, credentials):
            readiness = pool.readiness
            results = await asyncio.gather(*[
                readiness.available(pool.session, credentials[0], 0) for _ in range(8)
            ])
            assert all(result[0] for result in results)
            assert backends[0].probes == [credentials[0]]
            await readiness.available(pool.session, credentials[0], 0)
            assert len(backends[0].probes) == 1
            backends[0].status = 403
            assert not (await readiness.available(pool.session, credentials[1], 0))[0]
            assert backends[0].probes == credentials
            # Refresh a failed entry after the interval, without wall-clock sleeps.
            entry = readiness.entries[(pool_module.digest(credentials[1]), 0)]
            entry.checked_at -= readiness.INTERVAL
            backends[0].status = 200
            assert (await readiness.available(pool.session, credentials[1], 0))[0]
    asyncio.run(exercise())


def test_ready_peer_does_not_wait_for_hung_catalog_and_timeout_is_bounded(tmp_path):
    async def exercise():
        async with running_pool(tmp_path) as (_, pool, backends, credentials):
            backends[0].block = asyncio.Event()
            pool.readiness.TIMEOUT = 0.1
            healthy = await pool.readiness.available(pool.session, credentials[0], None)
            assert healthy == (False, True)
            # Hung primary is still in progress: success did not await its timeout.
            primary = pool.readiness.entries[(pool_module.digest(credentials[0]), 0)]
            assert not primary.task.done()
            healthy = await asyncio.wait_for(
                pool.readiness.available(pool.session, credentials[0], 0), timeout=1)
            assert not healthy[0]
            assert len(backends[0].probes) == 1
    asyncio.run(exercise())


@pytest.mark.parametrize("catalog,status,headers", [
    ({"data": []}, 200, {}),
    ({"data": [{"id": 123}]}, 200, {}),
    ({"data": [{"id": "x" * 70000}]}, 200, {}),
    ({"data": [{"id": "model"}]}, 503, {}),
    ({"data": [{"id": "model"}]}, 302, {"Location": "http://127.0.0.1:1/"}),
])
def test_invalid_catalog_is_not_ready(tmp_path, catalog, status, headers):
    async def exercise():
        async with running_pool(tmp_path) as (_, pool, backends, credentials):
            backends[0].catalog = catalog
            backends[0].status = status
            backends[0].catalog_headers = headers
            assert not (await pool.readiness.available(pool.session, credentials[0], 0))[0]
            assert backends[0].probes == [credentials[0]]
    asyncio.run(exercise())


@pytest.mark.parametrize("terminal", ["response.completed", "response.failed", "response.incomplete"])
def test_http_routing_auth_affinity_and_terminal_passthrough(tmp_path, terminal):
    async def exercise():
        async with running_pool(tmp_path) as (client, pool, backends, credentials):
            backends[0].status = 503
            backends[1].terminal = terminal
            async with client.post("/v1/responses", json={}) as response:
                assert response.status == 401
            assert not any(backend.probes for backend in backends)
            headers = {"Authorization": credentials[0]}
            async with client.post("/v1/responses", headers=headers,
                                   json={"prompt_cache_key": "chain", "stream": True}) as response:
                assert response.status == 200
                body = await response.text()
                assert body.count('"type":"' + terminal + '"') == 1
            assert not backends[0].submissions
            assert len(backends[1].submissions) == 1
            pool.readiness.unavailable(credentials[0], 1)
            for payload in ({"previous_response_id": "resp-1"}, {"prompt_cache_key": "chain"},
                            {"previous_response_id": "legacy-primary"}, {}):
                async with client.post("/v1/responses", headers=headers, json=payload) as response:
                    assert response.status == 503
            assert not backends[0].submissions
            assert len(backends[1].submissions) == 1
    asyncio.run(exercise())


def test_backend_error_is_not_replayed(tmp_path):
    async def exercise():
        async with running_pool(tmp_path) as (client, pool, backends, credentials):
            backends[0].status = 503
            backends[1].generation_status = 500
            async with client.post("/v1/responses", headers={"Authorization": credentials[0]},
                                   json={"stream": True}) as response:
                assert response.status == 500
                assert (await response.json())["error"] == "scheduler unavailable"
            assert not backends[0].submissions
            assert len(backends[1].submissions) == 1
    asyncio.run(exercise())


def test_cancelled_waiter_does_not_cancel_shared_probe(tmp_path):
    async def exercise():
        async with running_pool(tmp_path) as (_, pool, backends, credentials):
            backends[0].block = asyncio.Event()
            waiter = asyncio.create_task(pool.readiness.available(pool.session, credentials[0], 0))
            # Yield once so available has installed its shared probe task.
            await asyncio.sleep(0)
            entry = pool.readiness.entries[(pool_module.digest(credentials[0]), 0)]
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            assert not entry.task.cancelled()
            backends[0].block.set()
            assert (await pool.readiness.available(pool.session, credentials[0], 0))[0]
            assert backends[0].probes == [credentials[0]]
    asyncio.run(exercise())


def test_probe_capacity_fails_closed_without_unbounded_tasks(tmp_path):
    async def exercise():
        async with running_pool(tmp_path) as (_, pool, backends, credentials):
            readiness = pool.readiness
            readiness.MAX_ENTRIES = 1
            backends[0].block = asyncio.Event()
            waiter = asyncio.create_task(readiness.available(pool.session, credentials[0], 0))
            await asyncio.sleep(0)
            assert await readiness.available(pool.session, credentials[1], 0) == (False, False)
            assert len(readiness.entries) == 1
            await readiness.close()
            assert await waiter == (False, False)
            assert not readiness.entries
    asyncio.run(exercise())


def legacy_affinity_db(path):
    # Construct the actual pre-expansion schema, not a DB made by current code.
    rows = [(pool_module.digest(identity), kind, pool_module.digest("shared"), owner)
            for identity, owner in (("alice", 0), ("bob", 1))
            for kind in ("response", "cache")]
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE configuration (name TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT INTO configuration VALUES ('primary', 'one'), ('secondary', 'two');
            CREATE TABLE ownership (
                identity TEXT NOT NULL, kind TEXT NOT NULL, value TEXT NOT NULL,
                backend INTEGER NOT NULL CHECK(backend IN (0,1)),
                PRIMARY KEY(identity, kind, value)
            );
        """)
        db.executemany("INSERT INTO ownership VALUES (?,?,?,?)", rows)
    return sorted(rows)


@pytest.mark.parametrize("count", [2, 4])
def test_legacy_migration_preserves_exact_identity_and_digest_rows(tmp_path, count):
    path = tmp_path / "affinity.sqlite"
    before = legacy_affinity_db(path)
    urls = ("one", "two", "three", "four")[:count]
    affinity = pool_module.Affinity(path, urls)
    try:
        assert sorted(affinity.db.execute("SELECT * FROM ownership")) == before
        assert affinity.db.execute("PRAGMA user_version").fetchone() == (1,)
        assert affinity.db.execute(
            "SELECT ordinal, url FROM backend_endpoints ORDER BY ordinal"
        ).fetchall() == list(enumerate(urls))
        for identity, owner in (("alice", 0), ("bob", 1)):
            assert affinity.pinned(pool_module.digest(identity), "shared", "shared") == owner
        assert affinity.owner(pool_module.digest("other"), "response", "shared") is None
        # Both the new CHECK and the configured-endpoint foreign key are active.
        for invalid in (-1, count, 4):
            with pytest.raises(sqlite3.IntegrityError):
                affinity.remember("invalid", str(invalid), invalid)
        if count == 4:
            for owner in (2, 3):
                affinity.remember("new", f"response-{owner}", owner)
    finally:
        affinity.db.close()
    reopened = pool_module.Affinity(path, urls)
    try:
        for row in before:
            assert reopened.db.execute(
                "SELECT backend FROM ownership WHERE identity=? AND kind=? AND value=?",
                row[:3],
            ).fetchone() == (row[3],)
        if count == 4:
            assert reopened.pinned("new", "response-3", None) == 3
    finally:
        reopened.db.close()


def test_failed_migration_rolls_back_schema_endpoints_and_owners(tmp_path, monkeypatch):
    path = tmp_path / "affinity.sqlite"
    before = legacy_affinity_db(path)
    connect = sqlite3.connect

    def fail_drop(*args, **kwargs):
        db = connect(*args, **kwargs)
        db.set_authorizer(lambda action, name, *_:
                          sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_DROP_TABLE
                          and name == "ownership" else sqlite3.SQLITE_OK)
        return db

    with monkeypatch.context() as patch:
        patch.setattr(pool_module.sqlite3, "connect", fail_drop)
        with pytest.raises(sqlite3.DatabaseError):
            pool_module.Affinity(path, ("one", "two", "three", "four"))
    with connect(path) as db:
        assert sorted(db.execute("SELECT * FROM ownership")) == before
        assert db.execute("PRAGMA user_version").fetchone() == (0,)
        assert {row[0] for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )} == {"configuration", "ownership"}
        assert dict(db.execute("SELECT * FROM configuration")) == {
            "primary": "one", "secondary": "two"}
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("INSERT INTO ownership VALUES ('new','response','new',2)")
    recovered = pool_module.Affinity(path, ("one", "two", "three", "four"))
    recovered.db.close()


def test_configuration_is_transactionally_append_only(tmp_path):
    path = tmp_path / "affinity.sqlite"
    before = legacy_affinity_db(path)
    with pytest.raises(ValueError):
        pool_module.Affinity(path, ("two", "one", "three", "four"))
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (0,)
        assert sorted(db.execute("SELECT * FROM ownership")) == before
    urls = ("one", "two", "three", "four")
    for count in (2, 3, 4):
        affinity = pool_module.Affinity(path, urls[:count])
        affinity.remember("owner", f"response-{count - 1}", count - 1)
        affinity.db.close()
    for invalid in (urls[:2], urls[:3], ("two", "one", "three", "four"),
                    ("one", "two", "four", "three"), ("one", "two", "three", "replacement")):
        with pytest.raises(ValueError, match="append only"):
            pool_module.Affinity(path, invalid)
    affinity = pool_module.Affinity(path, urls)
    try:
        assert affinity.db.execute(
            "SELECT ordinal, url FROM backend_endpoints ORDER BY ordinal"
        ).fetchall() == list(enumerate(urls))
        for owner in (1, 2, 3):
            assert affinity.owner("owner", "response", f"response-{owner}") == owner
    finally:
        affinity.db.close()


def test_four_owner_http_affinity_identity_isolation_and_no_replay(tmp_path):
    async def exercise():
        async with running_pool(tmp_path, count=4) as (client, pool, backends, credentials):
            headers = {"Authorization": credentials[0]}
            await asyncio.gather(*[
                pool.readiness.available(pool.session, credentials[0], owner)
                for owner in range(4)
            ])
            assert pool.readiness.snapshot(credentials[0]) == (True,) * 4
            for owner in range(4):
                pool.inflight[:] = [1] * 4
                pool.inflight[owner] = 0
                async with client.post("/v1/responses", headers=headers,
                                       json={"prompt_cache_key": f"cache-{owner}"}) as response:
                    assert response.status == 200
                    assert f'"id":"resp-{owner}"' in await response.text()
                pool.inflight[:] = [0] * 4
                async with client.post("/v1/responses", headers=headers,
                                       json={"previous_response_id": f"resp-{owner}",
                                             "prompt_cache_key": f"cache-{owner}"}) as response:
                    assert response.status == 200
                    await response.read()
            assert [len(backend.submissions) for backend in backends] == [2] * 4
            # Cache spelling is shared across identities, ownership is not.
            await pool.readiness.available(pool.session, credentials[1], 3)
            async with client.post("/v1/responses", headers={"Authorization": credentials[1]},
                                   json={"prompt_cache_key": "cache-2"}) as response:
                assert response.status == 200
                assert '"id":"resp-3"' in await response.text()
            async with client.post("/v1/responses", headers=headers,
                                   json={"previous_response_id": "resp-2",
                                         "prompt_cache_key": "cache-3"}) as response:
                assert response.status == 409
            backends[3].generation_status = 500
            async with client.post("/v1/responses", headers=headers,
                                   json={"previous_response_id": "resp-3"}) as response:
                assert response.status == 500
                await response.read()
            pool.readiness.unavailable(credentials[0], 3)
            for payload in ({"previous_response_id": "resp-3"}, {"prompt_cache_key": "cache-3"}):
                async with client.post("/v1/responses", headers=headers, json=payload) as response:
                    assert response.status == 503
            assert [len(backend.submissions) for backend in backends] == [2, 2, 2, 4]
            assert pool.inflight == [0] * 4
    asyncio.run(exercise())


def test_four_replica_pinned_probe_and_independent_slots(tmp_path):
    async def exercise():
        async with running_pool(tmp_path, count=4) as (_, pool, backends, credentials):
            healthy = await pool.readiness.available(pool.session, credentials[0], 3)
            assert healthy == (False, False, False, True)
            assert [len(backend.probes) for backend in backends] == [0, 0, 0, 1]
            assert len(pool.slots) == 4
            assert len({id(slot) for slot in pool.slots}) == 4
            for slot in pool.slots:
                for _ in range(4):
                    assert not slot.locked()
                    await slot.acquire()
                assert slot.locked()
                for _ in range(4):
                    slot.release()
            for backend in backends[:3]:
                backend.block = asyncio.Event()
            healthy = await pool.readiness.available(pool.session, credentials[0], None)
            assert healthy == (False, False, False, True)
            assert all(not pool.readiness.entries[(pool_module.digest(credentials[0]), owner)].task.done()
                       for owner in range(3))
    asyncio.run(exercise())


@pytest.mark.parametrize("urls", [("one",), ("one", "two", "three", "four", "five"),
                                  ("one", "two", "one")])
def test_invalid_backend_count_or_duplicates_do_not_create_database(tmp_path, urls):
    path = tmp_path / "affinity.sqlite"
    with pytest.raises(ValueError):
        pool_module.Affinity(path, urls)
    assert not path.exists()


def test_cli_accepts_repeated_additional_in_ordinal_order(tmp_path, monkeypatch):
    urls = [f"http://127.0.0.1:{port}" for port in range(31001, 31005)]
    monkeypatch.setattr(sys, "argv", ["pool", "--primary", urls[0], "--secondary", urls[1],
                                     "--additional", urls[2], "--additional", urls[3],
                                     "--api-key-store", str(tmp_path / "keys.json"),
                                     "--affinity-db", str(tmp_path / "affinity.sqlite")])

    def capture(app, **kwargs):
        try:
            assert app["pool"].urls == tuple(urls)
            assert app["pool"].inflight == [0] * 4
            assert kwargs["host"] == "127.0.0.1"
        finally:
            app["pool"].affinity.db.close()

    monkeypatch.setattr(pool_module.web, "run_app", capture)
    pool_module.main()


@pytest.mark.parametrize("additional", [["http://127.0.0.1:30082"],
                                       [f"http://127.0.0.1:{port}" for port in range(31003, 31006)]])
def test_cli_rejects_additional_self_loop_or_fifth_backend(tmp_path, monkeypatch, additional):
    argv = ["pool", "--primary", "http://127.0.0.1:31001", "--secondary", "http://127.0.0.1:31002",
            "--api-key-store", str(tmp_path / "keys.json"),
            "--affinity-db", str(tmp_path / "affinity.sqlite")]
    for url in additional:
        argv.extend(("--additional", url))
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as error:
        pool_module.main()
    assert error.value.code == 2
    assert not (tmp_path / "affinity.sqlite").exists()


def test_partial_endpoint_append_rolls_back_without_losing_owners(tmp_path):
    path = tmp_path / "affinity.sqlite"
    affinity = pool_module.Affinity(path, ("one", "two"))
    affinity.remember("original", "response", 1)
    with affinity.db:
        affinity.db.execute("""
            CREATE TRIGGER reject_fourth BEFORE INSERT ON backend_endpoints
            WHEN NEW.ordinal = 3 BEGIN
                SELECT RAISE(ABORT, 'injected append failure');
            END
        """)
    affinity.db.close()
    with pytest.raises(sqlite3.IntegrityError, match="injected append failure"):
        pool_module.Affinity(path, ("one", "two", "three", "four"))
    affinity = pool_module.Affinity(path, ("one", "two"))
    try:
        assert affinity.db.execute(
            "SELECT ordinal, url FROM backend_endpoints ORDER BY ordinal"
        ).fetchall() == [(0, "one"), (1, "two")]
        assert affinity.owner("original", "response", "response") == 1
        with affinity.db:
            affinity.db.execute("DROP TRIGGER reject_fourth")
    finally:
        affinity.db.close()
    affinity = pool_module.Affinity(path, ("one", "two", "three", "four"))
    try:
        assert affinity.owner("original", "response", "response") == 1
        affinity.remember("added", "response", 3)
        assert affinity.owner("added", "response", "response") == 3
    finally:
        affinity.db.close()
