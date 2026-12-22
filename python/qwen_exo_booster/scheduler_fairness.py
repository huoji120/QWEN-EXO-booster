"""CPU-only scheduling policy; physical KV/Mamba admission remains in SGLang."""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any


FOREGROUND = "foreground"
REFLECTION = "reflection"
MAINTENANCE = "maintenance"


def request_work_class(req: Any) -> str:
    params = getattr(req.sampling_params, "custom_params", None) or {}
    work_class = params.get("qwen_exo_work_class")
    if work_class in (FOREGROUND, REFLECTION, MAINTENANCE):
        return work_class
    if (
        params.get("qwen_exo_kind") == "internal"
        and params.get("qwen_exo_job_type") == "reflection_memory"
    ):
        return REFLECTION
    return FOREGROUND


def is_background_request(req: Any) -> bool:
    return request_work_class(req) != FOREGROUND


def work_class_preemption(req: Any, victim: Any) -> bool | None:
    """Override numeric priority only across the foreground/background boundary."""
    incoming_background = is_background_request(req)
    victim_background = is_background_request(victim)
    if incoming_background == victim_background:
        return None
    return victim_background


class WorkClassAdmission:
    """Supplemental background limits; SGLang owns physical admission/preemption."""

    def __init__(self, max_running_requests: int, active: Iterable[Any]):
        self.max_running_requests = max_running_requests
        self._owners: set[str] = set()
        self._counts = {FOREGROUND: 0, REFLECTION: 0, MAINTENANCE: 0}
        for req in active:
            if not req.finished():
                self.add(req)

    def add(self, req: Any) -> None:
        if req.rid not in self._owners:
            self._owners.add(req.rid)
            self._counts[request_work_class(req)] += 1

    def can_admit(self, req: Any) -> bool:
        if req.rid in self._owners:
            return True
        work_class = request_work_class(req)
        if work_class == FOREGROUND:
            # A full pool may have preemptible background owners. Foreground
            # must reach SGLang's physical-slot/KV gates and victim selection.
            return True
        if len(self._owners) >= self.max_running_requests:
            return False
        # Four background owners at most (1 reflection + 3 maintenance), and
        # leave a physical foreground slot whenever the pool has more than one.
        # A single-slot pool must serialize rather than permanently disable work.
        background = self._counts[REFLECTION] + self._counts[MAINTENANCE]
        if background >= max(1, self.max_running_requests - 1):
            return False
        limit = 1 if work_class == REFLECTION else 3
        return self._counts[work_class] < limit


class BackgroundPrefillFairness:
    """Track background priority and bounded decode service at chunk boundaries.

    Native MTP gets several decode turns per prefill: equal iteration counts do
    not give equal service when a prefill chunk takes much longer than decode.
    Time starts only on the first completed decode, not on submission of
    an overlapped prefill. The turn ceiling also guarantees owner progress.
    No request, cache, or token ownership lives here. An unscheduled chunk stays
    in Scheduler.chunked_req and uses the existing resume/abort/pause paths.
    """

    def __init__(self, *, decode_turns: int = 8, service_seconds: float = 0.0) -> None:
        if decode_turns < 1:
            raise ValueError("decode_turns must be positive")
        if service_seconds < 0:
            raise ValueError("service_seconds must be non-negative")
        self.last_was_background_prefill = False
        self._decode_turns = decode_turns
        self._decode_turns_remaining = 0
        self._service_seconds = service_seconds
        self._service_deadline = None
        self._extra_turns = 0

    def should_yield_to_decode(self, *, decoding: bool) -> bool:
        """Preserve the initial quantum. Extend fast decode, at most 3x."""
        if not decoding:
            return False
        return self._decode_turns_remaining > 0 or (
            self._extra_turns > 0 and self._service_deadline is not None
            and time.monotonic() < self._service_deadline
        )

    def decode_completed(self) -> None:
        if (self._service_seconds and self._service_deadline is None
                and self._decode_turns_remaining < self._decode_turns and self._extra_turns):
            self._service_deadline = time.monotonic() + self._service_seconds

    def should_yield(self, *, foreground_waiting: bool, foreground_decoding: bool) -> bool:
        return self.last_was_background_prefill and (
            foreground_waiting or foreground_decoding
        )

    def record_prefill(self, reqs: Iterable[Any]) -> None:
        self.last_was_background_prefill = any(is_background_request(req) for req in reqs)
        self._decode_turns_remaining = self._decode_turns
        self._service_deadline = None
        self._extra_turns = 2 * self._decode_turns if self._service_seconds else 0

    def record_decode(self) -> None:
        self.last_was_background_prefill = False
        if self._decode_turns_remaining > 0:
            self._decode_turns_remaining -= 1
        elif self._extra_turns:
            self._extra_turns -= 1


def fits_complete_prefill(req: Any, *, remaining_chunk_tokens: int, page_size: int) -> bool:
    """A yielded slot must not create a second persistent chunk owner."""
    tokens = len(req.full_untruncated_fill_ids) - len(req.prefix_indices)
    paged_tokens = -(-tokens // page_size) * page_size
    return paged_tokens <= remaining_chunk_tokens
