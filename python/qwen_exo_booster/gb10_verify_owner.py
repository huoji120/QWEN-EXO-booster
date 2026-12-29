# SPDX-License-Identifier: Apache-2.0
"""Four-row target verification on GB10. Experts, KV, sampling and draft stay local."""
from __future__ import annotations

import atexit
import ctypes as C
import logging
from contextlib import contextmanager
from pathlib import Path

import torch

from .gb10_head_peer import HIDDEN_SIZE, SHARD_ROWS, VOCAB_SIZE
from .gb10_verify_link import (
    HEADER,
    ROWS,
    Session,
    connect,
    identity,
    private_directory,
)

logger = logging.getLogger(__name__)
HEAD = "gb10-head"
AUDIT = "gb10-audit"


def selected_variant(directory: Path) -> str | None:
    """Read one atomic mode selector, never fall through to expert splitting."""
    try:
        mode = (directory / "mode").read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return None
    if mode == "local":
        return None
    if mode == "audit":
        return AUDIT
    if mode == "head":
        return HEAD
    raise ValueError("GB10 mode must be local, audit or head")


class GraphHead:
    """One session per target processor; never attach this object to the shared weight."""

    def __init__(self, directory: Path, profile: Path):
        self.directory = private_directory(directory)
        self.profile = profile
        self.variant = None
        self.checked = False
        self.session = None
        self.last_variant = None
        self.replays = 0
        self.failed = False

    def validate_runner(self, runner):
        if (runner.captured_req_width != ROWS or 1 not in runner.capture_bs
                or not runner.capture_forward_mode.is_target_verify()
                or runner.ragged_verify_mode or runner.enable_pdmux
                or getattr(runner, "record_nolora_graph", False)):
            raise ValueError("GB10 head requires an unambiguous single-request target verify graph")

    def _open(self, head):
        weight, scale = head.weight, head.sm120_weight_scale
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("GB10 head requires eager warmup before capture")
        runtime = C.CDLL("libcudart.so.13")
        self.launch = runtime.cudaLaunchHostFunc
        self.launch.argtypes = (C.c_void_p, C.c_void_p, C.c_void_p)
        self.launch.restype = C.c_int
        self.stream = torch.cuda.Stream(device=weight.device)
        self.counts = torch.zeros(2, dtype=torch.int64, device=weight.device)
        self.source = (weight.data_ptr(), scale.data_ptr())
        session = Session(self.directory)
        binding = identity(self.profile, weight[SHARD_ROWS:], scale[SHARD_ROWS:])
        sock = connect(self.directory)
        try:
            session.open(sock, 0, binding)
        except BaseException:
            sock.close()
            raise
        self.session = session
        atexit.register(self.close)

    def close(self):
        if self.session is not None:
            # A replay can run on a different stream from the capture lane.
            # Host callbacks borrow the session, so wait for the entire device.
            torch.cuda.synchronize(self.stream.device)
            self.session.close()
            self.session = None

    @contextmanager
    def recording(self, variant):
        if self.variant is not None or variant not in (HEAD, AUDIT):
            raise RuntimeError("Invalid GB10 capture variant")
        self.variant = variant
        self.checked = False
        try:
            yield
            if not self.checked:
                raise RuntimeError("GB10 verification did not run its full-head reference")
        finally:
            self.variant = None

    def project(self, hidden, head, bias):
        from sglang.jit_kernel.sm120_int8 import sm120_int8_gemm

        weight, scale = head.weight, head.sm120_weight_scale
        if (hidden.shape != (ROWS, HIDDEN_SIZE) or hidden.dtype != torch.bfloat16
                or not hidden.is_cuda or hidden.device != weight.device
                or not hidden.is_contiguous() or hidden.data_ptr() % 16
                or weight.shape != (VOCAB_SIZE, HIDDEN_SIZE) or bias is not None
                or not weight.is_contiguous() or not scale.is_contiguous()
                or getattr(head, "bias", None) is not None):
            raise ValueError("Expected aligned BF16 [4,2560] and unbiased G128 INT8 head")
        if self.session is None:
            self._open(head)
        if self.source != (weight.data_ptr(), scale.data_ptr()):
            raise RuntimeError("GB10 head changed after peer binding")
        session = self.session
        main = torch.cuda.current_stream(hidden.device)
        self.stream.wait_stream(main)
        with torch.cuda.stream(self.stream):
            session.request[HEADER:].copy_(hidden.view(torch.uint8).view(-1), non_blocking=True)
            rc = self.launch(self.stream.cuda_stream, session.lib.gb10_head_exchange, session.handle)
            if rc:
                raise RuntimeError(f"cudaLaunchHostFunc failed: {rc}")
            reply = session.reply.to(hidden.device, non_blocking=True)
            torch._assert_async(reply[:4].view(torch.int32), "GB10 head exchange failed")
        left = sm120_int8_gemm(hidden, weight[:SHARD_ROWS], scale[:SHARD_ROWS])
        main.wait_stream(self.stream)
        if not torch.cuda.is_current_stream_capturing():
            reply.record_stream(main)
        right = reply[HEADER:].view(torch.bfloat16).view(ROWS, SHARD_ROWS)
        joined = torch.cat((left, right), dim=1)
        if not self.checked or self.variant == AUDIT:
            expected = sm120_int8_gemm(hidden, weight, scale)
            mismatch = joined.view(torch.int16) != expected.view(torch.int16)
            if not torch.cuda.is_current_stream_capturing():
                if mismatch.any().item() or not torch.isfinite(joined).all().item():
                    raise RuntimeError("GB10 G128 split differs from the local head")
                self.checked = True
                logger.info("GB10 G128 head verified: rows=4 cut=%s", SHARD_ROWS)
            if self.variant == AUDIT:
                self.counts[0].add_(1)
                self.counts[1].add_((mismatch | ~torch.isfinite(joined)).sum())
                return expected
        return joined

    def replay_variant(self):
        if self.failed or not self.checked or not self.session:
            raise RuntimeError("Unverified GB10 head; restart both nodes")
        session = self.session
        if session.lib.gb10_head_error(session.handle):
            self.failed = True
            raise RuntimeError("GB10 transport failed; restart both nodes")
        variant = selected_variant(self.directory)
        changed = variant != self.last_variant
        if changed and self.last_variant == AUDIT:
            calls, errors = self.counts.tolist()
            logger.info("GB10 head audit calls=%d mismatches=%d", calls, errors)
            if not calls or errors:
                self.failed = True
                raise RuntimeError("GB10 live head audit failed")
        if changed and variant == AUDIT:
            self.counts.zero_()  # exclude graph warmup and previous audits
        if variant == HEAD:
            self.replays += 1
        if changed or (variant == HEAD and self.replays % 128 == 0):
            logger.info("GB10 variant=%s head_replays=%d peer_calls=%d", variant or "local",
                        self.replays, session.lib.gb10_head_calls(session.handle))
        self.last_variant = variant
        return variant
