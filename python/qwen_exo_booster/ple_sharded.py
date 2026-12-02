"""Private typed PLE row transport; never joins SGLang's process groups.

Only startup reads files. Requests carry little-endian int64 row IDs and replies
carry exact little-endian BF16 bits. HMAC authenticates each bounded frame and
binds it to fresh connection nonces. This is NOT encrypted: deploy exclusively
on a dedicated private interface/firewall (or encrypted private tunnel).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import hmac
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import secrets
import socket
import stat
import struct
import sys
import threading
import time
from typing import Any

import numpy as np
import torch

_MAGIC = b"PLE1"
_HEADER = struct.Struct("!4sBQQ")
_HELLO, _READY, _LOOKUP, _ROWS, _CLOSE, _ACK = range(1, 7)
_JSON_LIMIT = 16384
_PRIVATE = tuple(ipaddress.ip_network(x) for x in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7",
))


def _integer(value: Any, low: int, high: int, name: str) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in {low}..{high}")
    return value


def _private(address: str) -> str:
    ip = ipaddress.ip_address(address)
    if not any(ip.version == net.version and ip in net for net in _PRIVATE):
        raise ValueError("PLE transport requires literal RFC1918/ULA addresses")
    return str(ip)


def _hostname(name: str) -> str:
    if not isinstance(name, str) or re.fullmatch(r"[A-Za-z0-9_.-]{1,253}", name) is None:
        raise ValueError("PLE requires explicit socket.gethostname() identities")
    return name


def _digest(value: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("PLE requires lowercase SHA256 identities")
    return value


def _json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate PLE JSON key")
        result[key] = value
    return result


def _parse_json(raw: bytes):
    if len(raw) > _JSON_LIMIT:
        raise ValueError("oversized PLE control JSON")
    return json.loads(raw, object_pairs_hook=_unique_object)


@dataclass(frozen=True)
class PLEOwnerConfig:
    rank: int
    node: str
    address: str
    port: int
    device_index: int
    shard_start: int
    shard_end: int
    snapshot: str
    reserve_bytes: int

    def __post_init__(self):
        _integer(self.rank, 1, 2, "owner rank")
        _hostname(self.node)
        _private(self.address)
        _integer(self.port, 1, 65535, "owner port")
        _integer(self.device_index, 0, 1023, "device_index")
        _integer(self.shard_start, 0, 65535, "shard_start")
        _integer(self.shard_end, self.shard_start + 1, 65536, "shard_end")
        _integer(self.reserve_bytes, 1 << 30, 1 << 50, "reserve_bytes")
        if not isinstance(self.snapshot, str) or not self.snapshot or "\x00" in self.snapshot:
            raise ValueError("owner snapshot path is required")


@dataclass(frozen=True)
class DistributedPLEConfig:
    schema: int
    session_id: str
    manifest_sha256: str
    rank0_node: str
    rank0_address: str
    expected_shards: int
    total_rows: int
    embedding_dim: int
    rows_per_shard: int
    max_request_rows: int
    timeout_s: float
    idle_timeout_s: float
    secret_file: str
    owners: tuple[PLEOwnerConfig, ...]

    def __post_init__(self):
        if type(self.schema) is not int or self.schema != 1:
            raise ValueError("unsupported distributed PLE schema")
        if not isinstance(self.session_id, str) or re.fullmatch(r"[A-Za-z0-9_-]{16,128}", self.session_id) is None:
            raise ValueError("session_id must be 16..128 ASCII letters/digits/_/-")
        _digest(self.manifest_sha256)
        _hostname(self.rank0_node)
        _private(self.rank0_address)
        _integer(self.expected_shards, 1, 65536, "expected_shards")
        _integer(self.total_rows, 1, (1 << 63) - 1, "total_rows")
        _integer(self.embedding_dim, 1, 16384, "embedding_dim")
        _integer(self.rows_per_shard, 1, (1 << 63) - 1, "rows_per_shard")
        _integer(self.max_request_rows, 1, 65536, "max_request_rows")
        if self.max_request_rows * self.embedding_dim * 2 > 64 * 1024 * 1024:
            raise ValueError("PLE response limit exceeds 64 MiB")
        if not (self.expected_shards - 1) * self.rows_per_shard < self.total_rows <= self.expected_shards * self.rows_per_shard:
            raise ValueError("PLE geometry does not match shard count")
        for value in (self.timeout_s, self.idle_timeout_s):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("PLE timeouts must be finite")
        if not 1 <= self.timeout_s <= 3600 or not self.timeout_s <= self.idle_timeout_s <= 86400:
            raise ValueError("invalid PLE timeout bounds")
        if not isinstance(self.secret_file, str) or not self.secret_file.startswith("/") or "\x00" in self.secret_file:
            raise ValueError("secret_file must name an absolute dedicated private key file")
        if not isinstance(self.owners, tuple) or len(self.owners) not in (1, 2) or not all(isinstance(owner, PLEOwnerConfig) for owner in self.owners):
            raise ValueError("PLE requires an immutable tuple of one or two storage owners")
        next_shard = 0
        for rank, owner in enumerate(self.owners, 1):
            if owner.rank != rank or owner.shard_start != next_shard:
                raise ValueError("PLE owners must be contiguous ordered ranks/shard ranges")
            next_shard = owner.shard_end
        if next_shard != self.expected_shards:
            raise ValueError("PLE ownership must cover every shard exactly once")
        nodes = [self.rank0_node.casefold()] + [owner.node.casefold() for owner in self.owners]
        addresses = [self.rank0_address] + [owner.address for owner in self.owners]
        if len({ipaddress.ip_address(x).version for x in addresses}) != 1:
            raise ValueError("PLE deployment IP families must match")
        if len(set(nodes)) != len(nodes) or len({_private(x) for x in addresses}) != len(addresses):
            raise ValueError("PLE owners must be distinct dedicated hosts from rank zero")
        if len(_json(asdict(self))) > _JSON_LIMIT // 2:
            raise ValueError("PLE deployment configuration is oversized")

    @classmethod
    def from_file(cls, path: str | Path) -> "DistributedPLEConfig":
        with Path(path).open("rb") as source:
            data = _parse_json(source.read(_JSON_LIMIT + 1))
        if not isinstance(data, dict):
            raise ValueError("PLE deployment configuration must be an object")
        data["owners"] = tuple(PLEOwnerConfig(**owner) for owner in data["owners"])
        return cls(**data)

    @property
    def identity(self) -> str:
        return hashlib.sha256(_json(asdict(self))).hexdigest()

    @property
    def bank_identity(self) -> dict:
        return {"schema": 1, "manifest_sha256": self.manifest_sha256,
                "storage": "fp8_e4m3_rowscale", "total_rows": self.total_rows,
                "embedding_dim": self.embedding_dim, "rows_per_shard": self.rows_per_shard,
                "expected_shards": self.expected_shards, "source_global_scale": 1.0,
                "external_effective_values": True}

    def row_range(self, owner: PLEOwnerConfig) -> tuple[int, int]:
        return owner.shard_start * self.rows_per_shard, min(owner.shard_end * self.rows_per_shard, self.total_rows)

    def secret(self) -> bytes:
        if os.name != "posix" or not hasattr(os, "O_NOFOLLOW"):
            raise RuntimeError("PLE private key loading requires POSIX no-follow/ownership checks")
        descriptor = os.open(self.secret_file, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        with os.fdopen(descriptor, "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600 or info.st_uid != os.geteuid() or info.st_nlink != 1:
                raise ValueError("PLE key must be an owned, single-link regular file with mode 0600")
            if not 64 <= info.st_size <= 129:
                raise ValueError("PLE key file length is invalid")
            value = source.read(130).strip()
        if re.fullmatch(rb"[0-9a-fA-F]{64,128}", value) is None or len(value) % 2:
            raise ValueError("PLE key must contain 32..64 random bytes encoded as hex")
        return bytes.fromhex(value.decode("ascii"))


def _socket(address: str) -> socket.socket:
    return socket.socket(socket.AF_INET6 if ipaddress.ip_address(address).version == 6 else socket.AF_INET, socket.SOCK_STREAM)


def _recv_exact(sock: socket.socket, size: int) -> bytearray:
    result = bytearray(size)
    view = memoryview(result)
    offset = 0
    timeout = sock.gettimeout()
    if timeout is None or timeout <= 0:
        raise ValueError("PLE transport requires a bounded socket timeout")
    deadline = time.monotonic() + timeout
    try:
        while offset < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("PLE frame read deadline exceeded")
            sock.settimeout(remaining)
            received = sock.recv_into(view[offset:])
            if not received:
                raise ConnectionError("PLE peer closed the connection")
            offset += received
    finally:
        sock.settimeout(timeout)
    return result


class _Wire:
    def __init__(self, sock: socket.socket, key: bytes):
        # Small synchronous hashed-row batches should not wait for Nagle's
        # delayed-ACK cycle between the frame header, row bytes and MAC.
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.socket, self.key = sock, key

    def send(self, op: int, sequence: int, payload=b""):
        header = _HEADER.pack(_MAGIC, op, sequence, len(payload))
        mac = hmac.new(self.key, header, hashlib.sha256)
        mac.update(payload)
        more = getattr(socket, "MSG_MORE", 0)
        self.socket.sendall(header, more)
        if len(payload):
            self.socket.sendall(payload, more)
        self.socket.sendall(mac.digest())

    def receive(self, allowed: set[int], sequence: int, limit: int, exact: int | None = None):
        header = _recv_exact(self.socket, _HEADER.size)
        magic, op, received_sequence, size = _HEADER.unpack(header)
        if magic != _MAGIC or op not in allowed or received_sequence != sequence:
            raise ValueError("PLE frame type/sequence mismatch")
        if size > limit or (exact is not None and size != exact):
            raise ValueError("PLE frame length mismatch")
        payload = _recv_exact(self.socket, size)
        tag = _recv_exact(self.socket, 32)
        mac = hmac.new(self.key, header, hashlib.sha256)
        mac.update(payload)
        if not hmac.compare_digest(mac.digest(), tag):
            raise ValueError("PLE frame authentication failed")
        return op, payload

    def close(self):
        try:
            self.socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.socket.close()


def _handshake_base(config: DistributedPLEConfig, owner: PLEOwnerConfig):
    return {"protocol": 1, "deployment": config.identity, "manifest": config.manifest_sha256,
            "rank": owner.rank, "node": owner.node, "rank0_node": config.rank0_node,
            "rows": list(config.row_range(owner)), "dtype": "bf16-le",
            "bank": config.bank_identity}


def _session_key(key: bytes, client_nonce: str, server_nonce: str) -> bytes:
    return hmac.new(key, b"PLE1/session/" + bytes.fromhex(client_nonce + server_nonce), hashlib.sha256).digest()


def _nonce(value):
    return _digest(value)


class _OwnerClient:
    def __init__(self, config: DistributedPLEConfig, owner: PLEOwnerConfig, key: bytes):
        self.config, self.owner, self.sequence = config, owner, 1
        sock = _socket(owner.address)
        self.wire = _Wire(sock, key)
        try:
            if ipaddress.ip_address(owner.address).version != ipaddress.ip_address(config.rank0_address).version:
                raise ValueError("PLE rank0 and owner IP families must match")
            sock.settimeout(config.timeout_s)
            sock.bind((config.rank0_address, 0))
            sock.connect((owner.address, owner.port))
            nonce = secrets.token_hex(32)
            base = _handshake_base(config, owner)
            self.wire.send(_HELLO, 0, _json(dict(base, client_nonce=nonce)))
            _, payload = self.wire.receive({_READY}, 0, _JSON_LIMIT)
            peer = _parse_json(payload)
            if not isinstance(peer, dict) or set(peer) != set(base) | {"client_nonce", "server_nonce", "gpu_uuid"}:
                raise ValueError("PLE readiness schema mismatch")
            server_nonce = _nonce(peer["server_nonce"])
            uuid = peer["gpu_uuid"]
            if not isinstance(uuid, str) or not 1 <= len(uuid) <= 256:
                raise ValueError("PLE owner GPU UUID is absent")
            if peer != dict(base, client_nonce=nonce, server_nonce=server_nonce, gpu_uuid=uuid):
                raise ValueError("PLE owner immutable identity mismatch")
            self.gpu_uuid = uuid
            self.wire.key = _session_key(key, nonce, server_nonce)
        except BaseException:
            self.wire.close()
            raise

    def gather(self, ids: np.ndarray) -> torch.Tensor:
        count = ids.size
        if not 0 < count <= self.config.max_request_rows or ids.dtype != np.dtype("<i8"):
            raise ValueError("invalid PLE owner request")
        start, end = self.config.row_range(self.owner)
        if np.any(ids < start) or np.any(ids >= end):
            raise ValueError("PLE request violates owner row range")
        self.wire.send(_LOOKUP, self.sequence, memoryview(ids).cast("B"))
        length = count * self.config.embedding_dim * 2
        _, payload = self.wire.receive({_ROWS}, self.sequence, length, exact=length)
        self.sequence += 1
        return torch.frombuffer(payload, dtype=torch.bfloat16).view(count, self.config.embedding_dim)

    def close(self, graceful=True):
        try:
            if graceful:
                self.wire.send(_CLOSE, self.sequence)
                self.wire.receive({_ACK}, self.sequence, 0, exact=0)
        finally:
            self.wire.close()


class DistributedPLEStore:
    """Rank-zero zero-resident bank; eager lookup returns request-owned CPU BF16.

    Binding code must finish/copy rows into its stable graph input before capture.
    Storage GPUs decode locally, then stage BF16 through owner CPU and TCP to
    rank-zero CPU. This is not GPUDirect; the facade performs the final H2D copy.
    There is intentionally no disk fallback and no retry after transport failure.
    """
    def __init__(self, config: DistributedPLEConfig, manifest):
        if sys.byteorder != "little":
            raise RuntimeError("PLE wire requires little-endian hosts")
        if socket.gethostname() != config.rank0_node:
            raise ValueError("PLE model hostname differs from deployment")
        from sglang.srt.models.qwen4_ple_resident import ple_manifest_identity
        if ple_manifest_identity(manifest) != config.bank_identity:
            raise ValueError("PLE manifest identity differs from deployment")
        self.config, self.manifest = config, manifest
        self.identity = config.bank_identity
        self.owned_shard_range = (0, 0)
        self._lock = threading.Lock()
        self._closed = False
        self._clients: list[_OwnerClient] = []
        try:
            key = config.secret()
            for owner in config.owners:
                self._clients.append(_OwnerClient(config, owner, key))
            if len({client.gpu_uuid for client in self._clients}) != len(self._clients):
                raise ValueError("PLE owners must use distinct physical GPUs")
        except BaseException:
            self._abort()
            raise

    def _abort(self):
        self._closed = True
        for client in self._clients:
            client.wire.close()

    def lookup(self, input_ids: torch.Tensor, *, out=None) -> torch.Tensor:
        if out is not None:
            raise ValueError("distributed PLE returns request-owned CPU rows; facade owns output copies")
        if not isinstance(input_ids, torch.Tensor) or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("PLE row IDs must be int32/int64 tensors")
        if input_ids.device.type == "cuda":
            with torch.cuda.device(input_ids.device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("distributed PLE gather must run outside CUDA graph capture")
        shape = tuple(input_ids.shape)
        ids = input_ids.detach().to(device="cpu", dtype=torch.int64).reshape(-1).numpy()
        if np.any(ids < 0) or np.any(ids >= self.config.total_rows):
            raise ValueError("PLE row ID is outside the table")
        output = torch.empty((ids.size, self.config.embedding_dim), dtype=torch.bfloat16)
        with self._lock:
            if self._closed:
                raise RuntimeError("distributed PLE store is closed or failed")
            try:
                # Bound wire and routing scratch even for long prefill requests.
                limit = self.config.max_request_rows
                for begin in range(0, ids.size, limit):
                    chunk = ids[begin:begin + limit]
                    for client in self._clients:
                        start, end = self.config.row_range(client.owner)
                        positions = np.flatnonzero((chunk >= start) & (chunk < end))
                        if positions.size:
                            rows = client.gather(np.ascontiguousarray(chunk[positions], dtype="<i8"))
                            output[torch.from_numpy(positions + begin)] = rows
            except BaseException:
                self._abort()
                raise
        return output.view(*shape, self.config.embedding_dim)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            failure = None
            for client in self._clients:
                try:
                    client.close()
                except Exception as exc:
                    failure = failure or exc
            if failure is not None:
                raise RuntimeError("PLE peer graceful shutdown failed; sockets closed") from failure

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def serve_owner(config: DistributedPLEConfig, owner: PLEOwnerConfig, bank, *, on_ready=None):
    """Serve exactly one authenticated model lifecycle, then return/close sockets.

    Caller owns resident-bank teardown. Disconnects, invalid frames and timeouts
    fail closed, never reopen files or reconnect to an unverified replacement.
    """
    if sys.byteorder != "little" or socket.gethostname() != owner.node:
        raise ValueError("PLE worker byte order/hostname mismatch")
    if not torch.cuda.is_available() or torch.cuda.current_device() != owner.device_index:
        raise ValueError("PLE worker must select its configured CUDA device")
    uuid = str(getattr(torch.cuda.get_device_properties(owner.device_index), "uuid", ""))
    if not uuid or uuid == "None":
        raise ValueError("PLE worker requires GPU UUID identity")
    if bank.identity != config.bank_identity or bank.owned_shard_range != (owner.shard_start, owner.shard_end):
        raise ValueError("PLE worker bank identity/ownership differs from deployment")
    key = config.secret()
    listener = _socket(owner.address)
    wire = None
    try:
        listener.settimeout(config.idle_timeout_s)
        listener.bind((owner.address, owner.port))
        listener.listen(1)
        if on_ready is not None:
            on_ready()
        sock, peer = listener.accept()
        wire = _Wire(sock, key)
        listener.close()
        if ipaddress.ip_address(peer[0]) != ipaddress.ip_address(config.rank0_address):
            raise ValueError("PLE worker rejected a non-model peer address")
        sock.settimeout(config.timeout_s)
        _, payload = wire.receive({_HELLO}, 0, _JSON_LIMIT)
        hello = _parse_json(payload)
        base = _handshake_base(config, owner)
        if not isinstance(hello, dict) or set(hello) != set(base) | {"client_nonce"}:
            raise ValueError("PLE model handshake schema mismatch")
        nonce = _nonce(hello["client_nonce"])
        if hello != dict(base, client_nonce=nonce):
            raise ValueError("PLE model immutable identity mismatch")
        server_nonce = secrets.token_hex(32)
        wire.send(_READY, 0, _json(dict(base, client_nonce=nonce, server_nonce=server_nonce, gpu_uuid=uuid)))
        wire.key = _session_key(key, nonce, server_nonce)
        sequence = 1
        start, end = config.row_range(owner)
        while True:
            sock.settimeout(config.idle_timeout_s)
            # Read the fixed header under idle timeout, then bound payload time.
            header = _recv_exact(sock, _HEADER.size)
            magic, op, seq, length = _HEADER.unpack(header)
            if magic != _MAGIC or seq != sequence or op not in (_LOOKUP, _CLOSE):
                raise ValueError("PLE worker command/sequence mismatch")
            if (op == _CLOSE and length != 0) or (op == _LOOKUP and (length % 8 or not 0 < length <= config.max_request_rows * 8)):
                raise ValueError("PLE worker request length mismatch")
            sock.settimeout(config.timeout_s)
            payload = _recv_exact(sock, length)
            tag = _recv_exact(sock, 32)
            mac = hmac.new(wire.key, header, hashlib.sha256)
            mac.update(payload)
            if not hmac.compare_digest(mac.digest(), tag):
                raise ValueError("PLE worker request authentication failed")
            if op == _CLOSE:
                wire.send(_ACK, sequence)
                return
            ids = np.frombuffer(payload, dtype="<i8")
            if np.any(ids < start) or np.any(ids >= end):
                raise ValueError("PLE worker rejected unowned row IDs")
            result = bank.lookup(torch.from_numpy(ids).to(device=bank.device))
            if result.dtype != torch.bfloat16 or tuple(result.shape) != (ids.size, config.embedding_dim):
                raise RuntimeError("resident PLE returned invalid row representation")
            bits = result.detach().contiguous().view(torch.uint8).cpu().numpy()
            wire.send(_ROWS, sequence, memoryview(bits).cast("B"))
            sequence += 1
    finally:
        listener.close()
        if wire is not None:
            wire.close()
