# SPDX-License-Identifier: Apache-2.0
"""Standalone GB10 INT8 output-head peer. No model server or experts on this rank."""
from __future__ import annotations

import argparse
import json
import os
import socket
from pathlib import Path

import torch

from .gb10_head_peer import HIDDEN_SIZE, SHARD_ROWS, VOCAB_SIZE
from .gb10_verify_link import HEADER, ROWS, Session, identity, private_directory
from .sm121_dense_profile import validate_sm121_dense_profile_config


def load_shard(profile: Path):
    from safetensors import safe_open
    from sglang.srt.layers.quantization.sm120_dense import quantize_sm120_int8

    config = json.loads((profile / "config.json").read_bytes())
    validate_sm121_dense_profile_config(config)
    index = json.loads((profile / "model.safetensors.index.json").read_bytes())["weight_map"]
    names = [name for name in index if name.endswith("lm_head.weight")
             and not {"draft_model", "mtp", "vision_tower", "visual"}.intersection(name.split("."))]
    if len(names) != 1:
        raise ValueError("Expected one unshared target head")
    path = (profile / index[names[0]]).resolve(strict=True)
    if not path.is_relative_to(profile):
        raise ValueError("Head shard outside the selected profile")
    with safe_open(path, framework="pt", device="cpu") as f:
        tensor = f.get_slice(names[0])
        if tensor.get_shape() != [VOCAB_SIZE, HIDDEN_SIZE] or tensor.get_dtype() != "BF16":
            raise ValueError("Expected the original BF16 target head")
        return quantize_sm120_int8(tensor[SHARD_ROWS:].contiguous().cuda())


def capture(session, weight, scale, stream):
    from sglang.jit_kernel.sm120_int8 import sm120_int8_gemm

    source = session.request[HEADER:].view(torch.bfloat16).view(ROWS, HIDDEN_SIZE)
    output = session.reply[HEADER:].view(torch.bfloat16).view(ROWS, SHARD_ROWS)
    hidden = torch.empty_like(source, device="cuda")

    def run():
        hidden.copy_(source, non_blocking=True)
        output.copy_(sm120_int8_gemm(hidden, weight, scale), non_blocking=True)

    source.zero_()
    for _ in range(3):
        run()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
        run()
    for value in (0.125, -0.25, 0.0):
        source.fill_(value)
        run()
        stream.synchronize()
        reference = output.view(torch.int16).clone()
        output.fill_(float("nan"))
        graph.replay()
        stream.synchronize()
        if not torch.isfinite(output).all() or not torch.equal(reference, output.view(torch.int16)):
            raise RuntimeError("GB10 peer failed changed-input replay")
    # The graph holds raw pointers, including the external input allocation.
    return graph, hidden


@torch.inference_mode()
def serve(profile: Path, directory: Path):
    if torch.cuda.get_device_capability() != (12, 1):
        raise RuntimeError("GB10 verification peer requires CUDA SM121")
    session = Session(directory)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        weight, scale = load_shard(profile)
        binding = identity(profile, weight, scale)
        graph, _hidden = capture(session, weight, scale, stream)
    path = directory / "peer.sock"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(path))
        try:
            path.chmod(0o600)
            listener.listen(1)
            if not graph.raw_cuda_graph_exec():
                raise RuntimeError("GB10 head peer requires a CUDA graph executable")
            print(f"GB10 G128 head peer ready: rows={ROWS} shard={SHARD_ROWS}", flush=True)
            while True:
                conn, _ = listener.accept()
                with conn:
                    try:
                        session.open(conn, 1, binding)
                        rc = session.lib.gb10_head_serve(
                            session.handle, stream.cuda_stream, graph.raw_cuda_graph_exec()
                        )
                        calls = session.lib.gb10_head_calls(session.handle)
                        print(f"GB10 peer disconnected: calls={calls} status={rc}", flush=True)
                        if rc < 0:
                            raise RuntimeError(f"GB10 CUDA peer failed: {rc}")
                    except OSError as exc:
                        print(f"GB10 session rejected: {exc}", flush=True)
                    finally:
                        session.close()
        finally:
            path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--directory", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    serve(args.model_path.resolve(strict=True), private_directory(args.directory))


if __name__ == "__main__":
    main()
