"""Eager two-host output-vocabulary sharding of the fixed GB10 target head.

This is a private two-rank NCCL backend, not SGLang tensor parallelism. Rank zero
owns the model and transmits the already-quantized second vocabulary half once.
The peer runs only the unchanged G128 INT8 M=1..32 GEMM. Larger M must remain on
the ordinary full local head. No tensor/object pickling or global process-group
initialization is used. The dedicated rendezvous port must be on a trusted
private network: TCPStore/NCCL provide no transport authentication.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import timedelta
import json
import math
import re
import socket
import struct
import threading
from typing import Any

import torch
import torch.distributed as dist


VOCAB_SIZE = 248320
HIDDEN_SIZE = 2560
SHARD_ROWS = VOCAB_SIZE // 2
SCALE_GROUPS = HIDDEN_SIZE // 128
MAX_ROWS = 32
_PROTOCOL = 1
_MAGIC = b"GH01"
_COMMAND = struct.Struct("!4sBQI")
_PROJECT, _CLOSE, _FAIL, _ACK = 1, 2, 3, 4


@dataclass(frozen=True)
class HeadTPConfig:
    address: str
    port: int
    session_id: str
    rank0_node: str
    rank1_node: str
    device_index: int = 0
    timeout_s: float = 120.0
    idle_timeout_s: float = 3600.0

    def __post_init__(self) -> None:
        if (not isinstance(self.address, str) or not self.address.strip()
                or self.address in {"0.0.0.0", "::", "localhost", "127.0.0.1", "::1"}):
            raise ValueError("head TP requires an explicit reachable rank-zero address")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("head TP port must be in 1..65535")
        if (not isinstance(self.session_id, str)
                or re.fullmatch(r"[A-Za-z0-9_-]{16,128}", self.session_id) is None):
            raise ValueError("head TP session_id must be 16..128 ASCII letters/digits/_/-")
        for node in (self.rank0_node, self.rank1_node):
            if (not isinstance(node, str) or not node or len(node) > 253
                    or any(character.isspace() for character in node)):
                raise ValueError("head TP requires exact socket.gethostname() node names")
        if self.rank0_node.casefold() == self.rank1_node.casefold():
            raise ValueError("head TP requires two distinct hosts, not local replicas")
        if type(self.device_index) is not int or self.device_index < 0:
            raise ValueError("head TP device_index must be a nonnegative integer")
        for value in (self.timeout_s, self.idle_timeout_s):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("head TP timeouts must be finite numbers")
        if not 1 <= self.timeout_s <= 3600:
            raise ValueError("head TP timeout_s must be in 1..3600")
        if not self.timeout_s <= self.idle_timeout_s <= 86400:
            raise ValueError("head TP idle_timeout_s must be timeout_s..86400")


def _check_device(config: HeadTPConfig, rank: int) -> torch.device:
    expected = (config.rank0_node, config.rank1_node)[rank]
    if socket.gethostname() != expected:
        raise ValueError(f"head TP rank {rank} must run on hostname {expected!r}")
    if (not torch.cuda.is_available()
            or config.device_index >= torch.cuda.device_count()):
        raise ValueError("head TP requires the explicitly selected CUDA device")
    if torch.cuda.current_device() != config.device_index:
        raise ValueError("head TP current CUDA device differs from configured device")
    device = torch.device("cuda", config.device_index)
    if torch.cuda.get_device_capability(device) != (12, 1):
        raise ValueError("head TP requires SM121 on both hosts")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("head TP forbids CUDA graph capture")
    return device


def _packet(op: int, sequence: int, rows: int = 0) -> bytes:
    return _COMMAND.pack(_MAGIC, op, sequence, rows)


def _unpack(payload: bytes, sequence: int) -> tuple[int, int]:
    if len(payload) != _COMMAND.size:
        raise RuntimeError("head TP received a malformed command")
    magic, op, received_sequence, rows = _COMMAND.unpack(payload)
    if magic != _MAGIC or received_sequence != sequence:
        raise RuntimeError("head TP command protocol/order mismatch")
    if op not in {_PROJECT, _CLOSE, _FAIL, _ACK}:
        raise RuntimeError("head TP received an unknown command")
    if (op == _PROJECT and not 1 <= rows <= MAX_ROWS) or (op != _PROJECT and rows):
        raise RuntimeError("head TP command has invalid row count")
    return op, rows


class _Channel:
    """Own a direct backend: never register or destroy SGLang's default group."""

    def __init__(self, config: HeadTPConfig, rank: int):
        self.config = config
        self.rank = rank
        self.device = _check_device(config, rank)
        self.group: Any = None
        self.store: Any = None
        self.failure: str | None = None
        self.sequence = 0
        self.last_acknowledged_sequence: int | None = None
        self.local_identity: dict[str, Any] | None = None
        self.peer_identity: dict[str, Any] | None = None
        if not dist.is_nccl_available():
            raise RuntimeError("head TP requires PyTorch NCCL support")
        # Compilation precedes network rendezvous and never happens in capture.
        from sglang.jit_kernel.sm120_int8 import prepare_sm120_int8
        prepare_sm120_int8(HIDDEN_SIZE)
        timeout = timedelta(seconds=config.timeout_s)
        self.root_store = dist.TCPStore(
            config.address, config.port, world_size=2, is_master=rank == 0,
            timeout=timeout, wait_for_workers=False, multi_tenant=False,
        )
        self.store = dist.PrefixStore(f"gb10-head/{config.session_id}/", self.root_store)
        try:
            properties = torch.cuda.get_device_properties(self.device)
            uuid = str(getattr(properties, "uuid", ""))
            if not uuid or uuid == "None":
                raise RuntimeError("head TP requires a CUDA GPU UUID for device identity")
            identity = {
                "protocol": _PROTOCOL, "rank": rank, "node": socket.gethostname(),
                "device": config.device_index, "uuid": uuid,
                "capability": [12, 1], "vocab": VOCAB_SIZE, "hidden": HIDDEN_SIZE,
                "group_size": 128, "weight_dtype": "int8", "scale_dtype": "bfloat16",
                "timeout_s": config.timeout_s, "idle_timeout_s": config.idle_timeout_s,
            }
            self.store.set(f"identity/{rank}", json.dumps(identity).encode("utf-8"))
            peer_bytes = self.store.get(f"identity/{1-rank}")
            if len(peer_bytes) > 4096:
                raise RuntimeError("head TP peer identity is oversized")
            peer = json.loads(peer_bytes)
            expected = dict(identity, rank=1-rank,
                            node=(config.rank0_node, config.rank1_node)[1-rank])
            if not isinstance(peer, dict) or set(peer) != set(expected):
                raise RuntimeError("head TP peer identity schema mismatch")
            if (type(peer["device"]) is not int or peer["device"] < 0
                    or not isinstance(peer["uuid"], str) or not peer["uuid"]
                    or peer["uuid"] == uuid):
                raise RuntimeError("head TP peer must own a distinct physical CUDA device")
            expected.update(device=peer["device"], uuid=peer["uuid"])
            if peer != expected:
                raise RuntimeError("head TP peer contract or node identity mismatch")
            self.local_identity = identity
            self.peer_identity = peer
            options = dist.ProcessGroupNCCL.Options()
            options._timeout = timeout
            self.group = dist.ProcessGroupNCCL(
                dist.PrefixStore("nccl/", self.store), rank, 2, options,
            )
            # Fail startup rather than inherit a global-group cleanup convention.
            self._abort = getattr(self.group, "abort", None)
            self._shutdown = getattr(self.group, "shutdown", None)
            if self._abort is None:
                self._abort = getattr(self.group, "_abort", None)
            if self._shutdown is None:
                self._shutdown = getattr(self.group, "_shutdown", None)
            if not callable(self._abort) or not callable(self._shutdown):
                raise RuntimeError("head TP requires NCCL backend abort/shutdown lifecycle APIs")
        except BaseException as exc:
            self.fail(exc)
            raise

    def ensure_open(self) -> None:
        if self.failure is not None:
            raise RuntimeError(f"head TP is permanently failed: {self.failure}")
        if self.group is None:
            raise RuntimeError("head TP is closed")
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError("head TP CUDA device changed after initialization")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("head TP forbids CUDA graph capture")
        peer_key = f"failure/{1-self.rank}"
        if self.store.check([peer_key]):
            reason = self.store.get(peer_key).decode("utf-8", errors="replace")
            raise RuntimeError(f"head TP peer failed: {reason}")

    def wait(self, work: Any) -> None:
        # An explicit nonzero Work.wait timeout blocks the CPU until NCCL is
        # complete, unlike the default stream-only NCCL wait behavior.
        if not work.wait(timeout=timedelta(seconds=self.config.timeout_s)):
            raise TimeoutError("head TP NCCL operation did not complete")

    def send(self, tensor: torch.Tensor, peer: int) -> None:
        self.wait(self.group.send([tensor], peer, 0))

    def recv(self, tensor: torch.Tensor, peer: int) -> None:
        self.wait(self.group.recv([tensor], peer, 0))

    def command(self, op: int, rows: int = 0) -> int:
        self.sequence += 1
        self.store.set(f"command/{self.sequence}", _packet(op, self.sequence, rows))
        return self.sequence

    def acknowledge(self, sequence: int) -> None:
        payload = self.store.get(f"ack/{sequence}")
        op, _ = _unpack(payload, sequence)
        self.store.delete_key(f"ack/{sequence}")
        if op != _ACK:
            raise RuntimeError("head TP peer did not acknowledge the ordered operation")
        self.ensure_open()
        self.last_acknowledged_sequence = sequence

    def fail(self, exc: BaseException) -> None:
        if self.failure is not None:
            return
        self.failure = f"{type(exc).__name__}: {exc}"[:1024]
        # Best-effort notification is not recovery: this channel is terminal.
        if self.store is not None:
            try:
                self.store.set(f"failure/{self.rank}", self.failure.encode("utf-8"))
                if self.rank == 0:
                    self.command(_FAIL)
            except Exception:
                pass
        abort = getattr(self, "_abort", None)
        if callable(abort):
            try:
                abort()
            except Exception:
                pass
        self.group = None

    def shutdown(self) -> None:
        self._shutdown()
        self.group = None


class HeadTP:
    """Rank-zero target head; one ordered eager projection at a time.

    Callers retain the complete weights for M>32 and draft shortlists. This
    object never quantizes, changes sampler behavior, or falls back after peer
    failure. Returned logits have the original vocabulary order and BF16 dtype.
    """

    def __init__(self, config: HeadTPConfig, weight: torch.Tensor, scale: torch.Tensor):
        device = _check_device(config, 0)
        if (weight.device != device or weight.dtype != torch.int8
                or tuple(weight.shape) != (VOCAB_SIZE, HIDDEN_SIZE)
                or not weight.is_contiguous()):
            raise ValueError("head TP requires contiguous CUDA INT8 [248320,2560] weight")
        if (scale.device != device or scale.dtype != torch.bfloat16
                or tuple(scale.shape) != (VOCAB_SIZE, SCALE_GROUPS)
                or not scale.is_contiguous()):
            raise ValueError("head TP requires contiguous CUDA BF16 [248320,20] scales")
        self._lock = threading.Lock()
        self._channel = _Channel(config, 0)
        self._weight = weight[:SHARD_ROWS]
        self._scale = scale[:SHARD_ROWS]
        try:
            self._remote = torch.empty((MAX_ROWS, SHARD_ROWS), device=device,
                                       dtype=torch.bfloat16)
            self._reuse = torch.cuda.Event()
            self._reuse_recorded = False
            self._channel.send(weight[SHARD_ROWS:], 1)
            self._channel.send(scale[SHARD_ROWS:], 1)
            self._channel.acknowledge(0)
        except BaseException as exc:
            self._channel.fail(exc)
            raise

    @torch.no_grad()
    def project(self, x: torch.Tensor) -> torch.Tensor:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("head TP requires serialized single-request projections")
        try:
            channel = self._channel
            channel.ensure_open()
            if (x.device != channel.device or x.dtype != torch.bfloat16
                    or x.ndim != 2 or x.shape[1] != HIDDEN_SIZE
                    or not 1 <= x.shape[0] <= MAX_ROWS or not x.is_contiguous()):
                raise ValueError("head TP requires contiguous CUDA BF16 [M,2560], M=1..32")
            from sglang.jit_kernel.sm120_int8 import sm120_int8_gemm
            stream = torch.cuda.current_stream(channel.device)
            if self._reuse_recorded:
                stream.wait_event(self._reuse)
            sequence = channel.command(_PROJECT, x.shape[0])
            channel.send(x, 1)
            # Both ranks now independently compute disjoint vocabulary rows.
            local = sm120_int8_gemm(x, self._weight, self._scale)
            remote = self._remote[:x.shape[0]]
            channel.recv(remote, 1)
            channel.acknowledge(sequence)
            output = torch.cat((local, remote), dim=1)
            self._reuse.record(stream)
            self._reuse_recorded = True
            return output
        except BaseException as exc:
            self._channel.fail(exc)
            raise
        finally:
            self._lock.release()

    def close(self) -> None:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("head TP cannot close during a projection")
        try:
            channel = self._channel
            if channel.group is None:
                return
            channel.ensure_open()
            sequence = channel.command(_CLOSE)
            channel.acknowledge(sequence)
            channel.shutdown()
        except BaseException as exc:
            self._channel.fail(exc)
            raise
        finally:
            self._lock.release()

    def evidence(self) -> dict[str, Any]:
        """Return detached observed identities/ACK state, including after close."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("head TP evidence requires an idle projection channel")
        try:
            channel = self._channel
            # Round-trip the small JSON-native identities so callers cannot
            # mutate nested capability arrays inside the channel's evidence.
            return json.loads(json.dumps({
                "local_identity": channel.local_identity,
                "peer_identity": channel.peer_identity,
                "last_acknowledged_sequence": channel.last_acknowledged_sequence,
            }))
        finally:
            self._lock.release()


def run_peer(config: HeadTPConfig) -> None:
    """Run rank one without loading a model, adapters, or a default process group."""
    if not torch.cuda.is_available() or config.device_index >= torch.cuda.device_count():
        raise ValueError("head peer requires the explicitly selected CUDA device")
    torch.cuda.set_device(config.device_index)
    channel = _Channel(config, 1)
    try:
        weight = torch.empty((SHARD_ROWS, HIDDEN_SIZE), dtype=torch.int8,
                             device=channel.device)
        scale = torch.empty((SHARD_ROWS, SCALE_GROUPS), dtype=torch.bfloat16,
                            device=channel.device)
        inputs = torch.empty((MAX_ROWS, HIDDEN_SIZE), dtype=torch.bfloat16,
                             device=channel.device)
        channel.recv(weight, 0)
        channel.recv(scale, 0)
        channel.store.set("ack/0", _packet(_ACK, 0))
        from sglang.jit_kernel.sm120_int8 import sm120_int8_gemm
        while True:
            channel.ensure_open()
            channel.sequence += 1
            key = f"command/{channel.sequence}"
            # The finite idle timeout bounds orphan lifetime. Operations retain
            # their shorter timeout; no timeout is silently retried/reconnected.
            channel.store.set_timeout(timedelta(seconds=config.idle_timeout_s))
            try:
                payload = channel.store.get(key)
            finally:
                channel.store.set_timeout(timedelta(seconds=config.timeout_s))
            channel.store.delete_key(key)
            op, rows = _unpack(payload, channel.sequence)
            if op == _FAIL:
                raise RuntimeError("head TP owner terminated the session")
            if op == _CLOSE:
                channel.store.set(f"ack/{channel.sequence}", _packet(_ACK, channel.sequence))
                channel.shutdown()
                return
            if op != _PROJECT:
                raise RuntimeError("head TP worker expected PROJECT or CLOSE")
            x = inputs[:rows]
            channel.recv(x, 0)
            with torch.no_grad():
                output = sm120_int8_gemm(x, weight, scale)
            channel.send(output, 0)
            channel.store.set(f"ack/{channel.sequence}", _packet(_ACK, channel.sequence))
    except BaseException as exc:
        channel.fail(exc)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", required=True, help="private rank-zero TCPStore address")
    parser.add_argument("--port", required=True, type=int, help="dedicated rendezvous port")
    parser.add_argument("--session-id", required=True, help="unique session shared by both ranks")
    parser.add_argument("--rank0-node", required=True, help="exact rank-zero socket.gethostname()")
    parser.add_argument("--rank1-node", required=True, help="exact rank-one socket.gethostname()")
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--idle-timeout-s", type=float, default=3600.0)
    run_peer(HeadTPConfig(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
