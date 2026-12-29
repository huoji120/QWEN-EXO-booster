# SPDX-License-Identifier: Apache-2.0
"""Private rendezvous and pinned buffers for one ordered GB10 head session."""
from __future__ import annotations

import ctypes as C
import hashlib
import os
import socket
import stat
from pathlib import Path

import torch

from .gb10_head_peer import HIDDEN_SIZE, SHARD_ROWS

ROWS = 4
HEADER = 16
REQUEST_BYTES = HEADER + ROWS * HIDDEN_SIZE * 2
REPLY_BYTES = HEADER + ROWS * SHARD_ROWS * 2
LIBRARY = "libgb10_graph_head.so"


def private_directory(directory: Path) -> Path:
    if not directory.is_absolute():
        raise ValueError("GB10 head directory must be absolute")
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("GB10 head requires a private, owned directory (0700)")
    return directory


def identity(profile: Path, right_weight: torch.Tensor, right_scale: torch.Tensor) -> bytes:
    """Check both the profile and the exact G128 shard before any graph can use it."""
    digest = hashlib.sha256((profile / "config.json").read_bytes())
    for tensor in (right_weight, right_scale):
        for chunk in tensor.detach().split(2048):
            digest.update(memoryview(chunk.view(torch.uint8).cpu().numpy()))
    return b"GB10I8H1 " + digest.hexdigest().encode("ascii")


def rendezvous(sock: socket.socket, rank: int, binding: bytes) -> None:
    # Fixed size: do not consume the first UCP address bytes with a buffered reader.
    sock.settimeout(30)
    sock.sendall(bytes([rank]) + binding)
    expected = bytes([1 - rank]) + binding
    message = bytearray()
    while len(message) < len(expected):
        part = sock.recv(len(expected) - len(message))
        if not part:
            raise ConnectionError("GB10 head closed during rendezvous")
        message.extend(part)
    if message != expected:
        raise ConnectionError("GB10 head protocol, rank, profile or G128 shard mismatch")
    sock.settimeout(None)


def connect(directory: Path) -> socket.socket:
    endpoint = private_directory(directory) / "relay.sock"
    info = endpoint.lstat()
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
        raise ValueError("Expected an owned Unix socket at relay.sock")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(30)
        sock.connect(str(endpoint))
        return sock
    except BaseException:
        sock.close()
        raise


def load_transport(directory: Path):
    lib = C.CDLL(str(private_directory(directory) / LIBRARY), use_errno=True)
    ptr = C.c_void_p
    lib.gb10_head_open.argtypes = C.c_int, C.c_int, ptr, C.c_size_t, ptr, C.c_size_t
    lib.gb10_head_open.restype = ptr
    lib.gb10_head_close.argtypes = (ptr,)
    lib.gb10_head_close.restype = None
    lib.gb10_head_exchange.argtypes = (ptr,)
    lib.gb10_head_exchange.restype = None
    lib.gb10_head_calls.argtypes = (ptr,)
    lib.gb10_head_calls.restype = C.c_uint64
    lib.gb10_head_error.argtypes = (ptr,)
    lib.gb10_head_error.restype = C.c_int
    lib.gb10_head_serve.argtypes = ptr, ptr, ptr
    lib.gb10_head_serve.restype = C.c_int
    return lib


class Session:
    """The socket, callback and pinned tensors must outlive all graph replays."""

    def __init__(self, directory: Path):
        self.lib = load_transport(directory)
        self.request = torch.empty(REQUEST_BYTES, dtype=torch.uint8, pin_memory=True)
        self.reply = torch.empty(REPLY_BYTES, dtype=torch.uint8, pin_memory=True)
        self.handle = None
        self.socket = None

    def open(self, sock: socket.socket, rank: int, binding: bytes):
        if self.handle:
            raise RuntimeError("GB10 session already open")
        rendezvous(sock, rank, binding)
        self.handle = self.lib.gb10_head_open(
            sock.fileno(), rank, self.request.data_ptr(), self.request.numel(),
            self.reply.data_ptr(), self.reply.numel(),
        )
        if not self.handle:
            raise OSError(C.get_errno(), "GB10 UCX initialization failed")
        self.socket = sock

    def close(self):
        if self.handle:
            self.lib.gb10_head_close(self.handle)
            self.handle = None
            self.socket.close()
            self.socket = None
