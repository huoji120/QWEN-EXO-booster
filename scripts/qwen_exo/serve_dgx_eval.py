"""Launch native QWEN-EXO evaluation with no memory or THINK logit shaping.

Use a private runtime directory and an independently exported native adapter
profile. This entrypoint does not stop training or mutate its checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re


def server_arguments(profile: Path, runtime: Path, *, port: int, context: int):
    return [
        "--model-path", str(profile), "--served-model-name", "duckgpt-dgx-eval",
        "--host", "127.0.0.1", "--port", str(port),
        "--tp-size", "1", "--dtype", "bfloat16", "--quantization", "modelopt_mixed",
        "--moe-runner-backend", "marlin", "--disable-shared-experts-fusion",
        "--attention-backend", "flashinfer", "--sampling-backend", "flashinfer",
        "--kv-cache-dtype", "fp8_e4m3", "--context-length", str(context),
        "--mem-fraction-static", "0.80", "--max-running-requests", "4",
        "--max-total-tokens", str(context), "--max-prefill-tokens", "8192",
        "--chunked-prefill-size", "1024", "--page-size", "64",
        "--qwen4-ple-disk-path", str(profile), "--qwen4-ple-backend", "mmap",
        "--cuda-graph-backend-decode", "full", "--cuda-graph-backend-prefill", "disabled",
        "--cuda-graph-bs-decode", "1", "2", "3", "4",
        "--speculative-algorithm", "EAGLE", "--speculative-num-steps", "3",
        "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "4",
        "--speculative-draft-model-path", str(profile),
        "--speculative-draft-model-quantization", "modelopt_mixed",
        "--speculative-moe-runner-backend", "triton",
        "--speculative-use-rejection-sampling",
        "--speculative-accept-threshold-single", "1", "--speculative-accept-threshold-acc", "1",
        "--reasoning-parser", "qwen3", "--tool-call-parser", "qwen3_coder",
        "--default-chat-template-kwargs", json.dumps({"enable_thinking": True, "preserve_thinking": True}),
        "--enable-qwen-exo", "--qwen-exo-state-dir", str(runtime / "state"),
        "--qwen-exo-api-key-store", str(runtime / "api-keys.json"),
        "--qwen-exo-knowledge-dir", str(runtime / "knowledge"),
        "--qwen-exo-policy-data-dir", str(runtime / "policydata"),
        "--qwen-exo-cognition-dir", str(runtime / "cognition"),
        "--qwen-exo-observer-mode", "off", "--qwen-exo-reflection-memory-mode", "off",
        "--qwen-exo-response-compaction-mode", "off", "--qwen-exo-score-bias-mode", "off",
        "--no-qwen-exo-enable-policy-data", "--no-qwen-exo-enable-capsule",
        "--no-qwen-exo-force-auto-reasoning", "--no-qwen-exo-reasoning-session-once",
        "--qwen-exo-reasoning-mode", "fixed", "--qwen-exo-max-output-tokens", "32768",
        "--qwen-exo-max-reasoning-tokens", "32768",
        "--qwen-exo-reasoning-budget-min", "32768", "--qwen-exo-reasoning-budget-low", "32768",
        "--qwen-exo-reasoning-budget-medium", "32768", "--qwen-exo-reasoning-budget-high", "32768",
        "--qwen-exo-reasoning-budget-xhigh", "32768",
        "--qwen-exo-think-suppress-after-tokens", "0", "--qwen-exo-think-suppress-strength", "0",
        "--qwen-exo-think-landing-start-ratio", "1", "--qwen-exo-think-landing-bias", "0",
        "--watchdog-timeout", "1800",
    ]


def sha256_pin(value: str) -> str:
    if re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
        raise argparse.ArgumentTypeError("expected a 64-digit SHA256")
    return value.lower()


def configure_ple(args, parser, profile: Path) -> None:
    if args.ple_placement != "gpu" and args.ple_gpu_min_free_gib is not None:
        parser.error("--ple-gpu-min-free-gib requires --ple-placement gpu")
    reserve = 8.0 if args.ple_gpu_min_free_gib is None else args.ple_gpu_min_free_gib
    if not math.isfinite(reserve) or reserve <= 0 or reserve > (1 << 20):
        parser.error("PLE GPU reserve must be finite and in (0, 1048576] GiB")
    reserve_bytes = int(reserve * (1 << 30))
    if reserve_bytes <= 0:
        parser.error("PLE GPU reserve must be at least one byte")
    if args.ple_placement != "mmap":
        if args.ple_raw_cache_mib or args.ple_mmap_advice != "normal":
            parser.error("resident/sharded PLE cannot use mmap advice or raw-row caching")
        if args.ple_manifest_sha256 is None:
            parser.error("resident/sharded PLE requires --ple-manifest-sha256")
    if args.ple_placement == "sharded":
        if args.ple_sharded_config is None or args.ple_sharded_config_sha256 is None:
            parser.error("sharded PLE requires both config path and config SHA256")
    elif args.ple_sharded_config is not None or args.ple_sharded_config_sha256 is not None:
        parser.error("sharded configuration controls require --ple-placement sharded")
    if args.ple_manifest_sha256 is not None:
        from sglang.srt.models.qwen4_ple_nvme import PLEManifest

        marker = json.loads((profile / "native-ple.json").read_bytes())
        # Metadata-only admission here; the bank authenticates owned payloads at load.
        manifest = PLEManifest.from_snapshot(
            profile, expected_shards=marker["num_shards"], verify_only_shards=range(0),
            expected_manifest_sha256=args.ple_manifest_sha256,
        )
        if args.ple_placement != "mmap":
            from sglang.srt.models.qwen4_ple_resident import ple_manifest_identity

            ple_manifest_identity(manifest)
    if args.ple_placement == "sharded":
        from qwen_exo_booster.ple_sharded import DistributedPLEConfig

        path = args.ple_sharded_config.resolve()
        if hashlib.sha256(path.read_bytes()).hexdigest() != args.ple_sharded_config_sha256:
            parser.error("sharded PLE config SHA256 mismatch")
        remote = DistributedPLEConfig.from_file(path)
        if remote.manifest_sha256 != args.ple_manifest_sha256:
            parser.error("sharded PLE config and manifest SHA256 disagree")
        if remote.bank_identity != ple_manifest_identity(manifest):
            parser.error("sharded PLE config and native table geometry disagree")
        if Path(remote.secret_file).parent.resolve() != path.parent:
            parser.error("sharded PLE config and secret must share one dedicated private directory")
        remote.secret()  # Enforce the existing private-file contract before model loading.
    os.environ["QWEN_EXO_PLE_PLACEMENT"] = args.ple_placement
    os.environ["QWEN_EXO_PLE_GPU_MIN_FREE_BYTES"] = str(reserve_bytes)
    os.environ["QWEN_EXO_PLE_MANIFEST_SHA256"] = args.ple_manifest_sha256 or ""
    os.environ["QWEN_EXO_PLE_SHARDED_CONFIG"] = (
        str(args.ple_sharded_config.resolve()) if args.ple_sharded_config is not None else ""
    )


def configure_head_tp(args, parser, *, dense_int8: bool) -> bool:
    values = {
        "ADDR": args.head_tp_addr, "PORT": args.head_tp_port,
        "SESSION_ID": args.head_tp_session_id, "RANK0_NODE": args.head_tp_rank0_node,
        "RANK1_NODE": args.head_tp_rank1_node,
    }
    enabled = any(value is not None for value in values.values()) or args.head_tp_timeout is not None
    if enabled:
        if not all(value is not None and str(value).strip() for value in values.values()):
            parser.error("head TP requires addr, port, session-id, rank0-node and rank1-node together")
        if not dense_int8:
            parser.error("head TP requires the marked SM121 G128 INT8 profile")
        if args.sm121_breakable_prefill:
            parser.error("head TP requires eager prefill; breakable prefill is incompatible")
        from qwen_exo_booster.gb10_head_peer import HeadTPConfig

        timeout = 120.0 if args.head_tp_timeout is None else args.head_tp_timeout
        HeadTPConfig(address=args.head_tp_addr, port=args.head_tp_port,
                     session_id=args.head_tp_session_id, rank0_node=args.head_tp_rank0_node,
                     rank1_node=args.head_tp_rank1_node, timeout_s=timeout)
        values["TIMEOUT"] = timeout
    else:
        values["TIMEOUT"] = None
    # Explicit CLI ownership prevents inherited partial peer controls activating TP.
    for name, value in values.items():
        os.environ["QWEN_EXO_GB10_HEAD_TP_" + name] = "" if value is None else str(value)
    return enabled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--port", type=int, default=30080)
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--draft-vocab-map", type=Path,
                        help="Opt-in identity-bound BF16 draft shortlist; full target head is unchanged")
    parser.add_argument("--sm121-kernel-candidates", action="store_true",
                        help="Opt in to unvalidated GB10 HC/LoRA kernels; requires separate GPU acceptance")
    parser.add_argument("--sm121-persistent-moe", action="store_true",
                        help="Opt-in GB10 occupancy-sized persistent MoE for unadapted experts")
    parser.add_argument("--sm121-joint-a-prefill", action="store_true",
                        help="Allow accepted FP32 rounding differences in 128..1024-row joint-A")
    parser.add_argument("--sm121-draft-int8", action="store_true",
                        help="Reuse selected main-head INT8 rows for draft logits without requantization")
    parser.add_argument("--routed-finish-fusion", action="store_true",
                        help="Fuse native routed split finish/activation with unchanged rounding")
    parser.add_argument("--native-routed-input-reuse", action="store_true",
                        help="Opt in to exact routed input and stable route-plan reuse")
    parser.add_argument("--native-routed-tensorcore", action="store_true",
                        help="Separate BF16 Tensor Core base-projection experiment; changes accumulation order")
    parser.add_argument("--native-routed-grouped-gemm", action="store_true",
                        help="Experiment: use same-expert multi-row BF16 MMA at eligible prefill sizes")
    parser.add_argument("--ple-raw-cache-mib", type=int, choices=range(9), default=0,
                        help="Bounded mmap raw-row cache per PLE embedding; default disabled")
    parser.add_argument("--ple-mmap-advice", choices=("normal", "random"), default="normal",
                        help="Optional Linux random-access hint for hashed PLE row mappings")
    parser.add_argument("--ple-placement", choices=("mmap", "gpu", "sharded"), default="mmap")
    parser.add_argument("--ple-gpu-min-free-gib", type=float,
                        help="GPU placement headroom in GiB, default 8; not a bank-size limit")
    parser.add_argument("--ple-manifest-sha256", type=sha256_pin)
    parser.add_argument("--ple-sharded-config", type=Path)
    parser.add_argument("--ple-sharded-config-sha256", type=sha256_pin,
                        help="SHA256 of the exact sharded config file bytes")
    parser.add_argument("--head-tp-addr")
    parser.add_argument("--head-tp-port", type=int)
    parser.add_argument("--head-tp-session-id")
    parser.add_argument("--head-tp-rank0-node")
    parser.add_argument("--head-tp-rank1-node")
    parser.add_argument("--head-tp-timeout", type=float,
                        help="Optional peer timeout in seconds, default 120; requires full head TP controls")
    parser.add_argument("--sm121-breakable-prefill", action="store_true",
                        help="Opt in to single-request 1024-token segmented prefill graphs")
    parser.add_argument("--mtp-steps", type=int, choices=(1, 2, 3), default=3,
                        help="Matched MTP experiment; verify width is steps+1, exact sampler unchanged")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.sm121_joint_a_prefill and not args.sm121_kernel_candidates:
        parser.error("--sm121-joint-a-prefill requires --sm121-kernel-candidates")
    if args.native_routed_tensorcore and (args.native_routed_input_reuse or args.routed_finish_fusion):
        parser.error("Tensor Core routed execution is separate from input-reuse and split-finish experiments")
    if args.native_routed_grouped_gemm and (args.native_routed_input_reuse or args.native_routed_tensorcore):
        parser.error("Grouped expert GEMM must be measured separately from other routed projection experiments")
    profile, runtime = args.profile.resolve(), args.runtime.resolve()
    config = json.loads((profile / "config.json").read_text())
    from qwen_exo_booster.sm121_dense_profile import (
        configure_sm121_dense_profile_arguments, sm121_dense_profile_enabled,
    )
    dense_int8 = sm121_dense_profile_enabled(config)
    if args.sm121_draft_int8 and (not dense_int8 or args.draft_vocab_map is None):
        parser.error("--sm121-draft-int8 requires the independent INT8 profile and a draft vocabulary map")
    if "qwen_exo_sm120_fast" in config or "qwen_exo_sm120_fast" in config.get("text_config", {}):
        raise ValueError("GB10 evaluation must not bypass the PRO6000-specific SM120 profile guard")
    if not config.get("qwen_exo_native_mid_lora"):
        raise ValueError("Evaluation requires an explicitly bound trained native adapter")
    ratio = config.get("text_config", config).get("indexer_compress_ratio")
    if type(ratio) is not int or ratio < 2 or args.mtp_steps + 1 > ratio:
        raise ValueError(
            "MTP verify width must fit the current QSA candidate ring "
            f"(steps+1 <= indexer_compress_ratio={ratio}); multi-window verification is not implemented"
        )
    configure_ple(args, parser, profile)
    head_tp = configure_head_tp(args, parser, dense_int8=dense_int8)
    os.environ["QWEN_EXO_MEMORY_ENABLED"] = "0"
    os.environ["QWEN_EXO_API_KEY_STORE"] = str(runtime / "api-keys.json")
    os.environ["SGLANG_MAMBA_SSM_DTYPE"] = "bfloat16"
    os.environ["SGLANG_MAMBA_CONV_DTYPE"] = "bfloat16"
    os.environ["QWEN_EXO_SM121_KERNEL_CANDIDATES"] = "1" if args.sm121_kernel_candidates else "0"
    os.environ["QWEN_EXO_SM121_PERSISTENT_MOE"] = "1" if args.sm121_persistent_moe else "0"
    os.environ["QWEN_EXO_ROUTED_FINISH_FUSION"] = "1" if args.routed_finish_fusion else "0"
    os.environ["QWEN_EXO_SM121_JOINT_A_PREFILL"] = "1" if args.sm121_joint_a_prefill else "0"
    os.environ["QWEN_EXO_SM121_DRAFT_INT8"] = "1" if args.sm121_draft_int8 else "0"
    os.environ["QWEN_EXO_NATIVE_ROUTED_INPUT_REUSE"] = "1" if args.native_routed_input_reuse else "0"
    os.environ["QWEN_EXO_NATIVE_ROUTED_TENSORCORE"] = "1" if args.native_routed_tensorcore else "0"
    os.environ["QWEN_EXO_NATIVE_ROUTED_GROUPED_GEMM"] = "1" if args.native_routed_grouped_gemm else "0"
    os.environ["QWEN_EXO_PLE_RAW_CACHE_BYTES"] = str(args.ple_raw_cache_mib * 1024 * 1024)
    os.environ["QWEN_EXO_PLE_MMAP_ADVICE"] = args.ple_mmap_advice
    argv = server_arguments(profile, runtime, port=args.port, context=args.context)
    argv[argv.index("--speculative-num-steps") + 1] = str(args.mtp_steps)
    argv[argv.index("--speculative-num-draft-tokens") + 1] = str(args.mtp_steps + 1)
    if args.sm121_breakable_prefill:
        argv[argv.index("--cuda-graph-backend-prefill") + 1] = "breakable"
        argv += ["--qwen4-experimental-breakable-prefill", "--cuda-graph-bs-prefill", "1024"]
    if args.draft_vocab_map is not None:
        # The independent INT8 contract also validates the map below.
        if not dense_int8:
            from sglang.srt.layers.qwen4_draft_head import load_draft_vocab_map
            load_draft_vocab_map(args.draft_vocab_map, model_path=profile, tokenizer_path=profile)
        argv += ["--speculative-token-map", str(args.draft_vocab_map.resolve())]
    argv = configure_sm121_dense_profile_arguments(argv)
    if head_tp:
        argv[argv.index("--cuda-graph-backend-decode") + 1] = "disabled"
        argv[argv.index("--cuda-graph-backend-prefill") + 1] = "disabled"
        graph_bs = argv.index("--cuda-graph-bs-decode")
        del argv[graph_bs:graph_bs + 5]
    key = args.key_file.read_text().strip()
    if not key.startswith("qxk_") or len(key) < 40:
        raise ValueError("Independent evaluation API key is required")
    from qwen_exo_booster.api_keys import ApiKeyStore
    if not ApiKeyStore(runtime / "api-keys.json").validate_token(key):
        raise ValueError("Evaluation key must be issued by the private runtime registry")
    from sglang.srt.server_args import ServerArgs, prepare_server_args
    if args.prepare_only:
        # Parse the real CLI without __post_init__ probing/allocating a GPU.
        argument_parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(argument_parser)
        server_args = argument_parser.parse_args(argv + ["--api-key", key])
        print(json.dumps({"prepared": True, "memory_enabled": False,
                          "think_suppression": False, "think_landing": False,
                          "speculative_algorithm": server_args.speculative_algorithm,
                          "moe_runner_backend": server_args.moe_runner_backend,
                          "context_length": server_args.context_length,
                          "draft_vocab_map": server_args.speculative_token_map,
                          "sm121_kernel_candidates": args.sm121_kernel_candidates,
                          "sm121_persistent_moe": args.sm121_persistent_moe,
                          "sm121_joint_a_prefill": args.sm121_joint_a_prefill,
                          "sm121_draft_int8": args.sm121_draft_int8,
                          "routed_finish_fusion": args.routed_finish_fusion,
                          "native_routed_input_reuse": args.native_routed_input_reuse,
                          "native_routed_tensorcore": args.native_routed_tensorcore,
                          "native_routed_grouped_gemm": args.native_routed_grouped_gemm,
                          "ple_raw_cache_mib_per_embedding": args.ple_raw_cache_mib,
                          "ple_mmap_advice": args.ple_mmap_advice,
                          "ple_placement": args.ple_placement,
                          "ple_gpu_min_free_bytes": int(os.environ["QWEN_EXO_PLE_GPU_MIN_FREE_BYTES"]),
                          "ple_manifest_sha256": args.ple_manifest_sha256,
                          "ple_sharded_config_sha256": args.ple_sharded_config_sha256,
                          "head_tp": head_tp,
                          "cuda_graph_backend_decode": server_args.cuda_graph_backend_decode,
                          "cuda_graph_backend_prefill": server_args.cuda_graph_backend_prefill,
                          "sm121_breakable_prefill": args.sm121_breakable_prefill,
                          "mtp_steps": args.mtp_steps,
                          "gpu_acceptance_performed": False}))
        return
    for name in ("state", "knowledge", "policydata", "cognition"):
        directory = runtime / name
        directory.mkdir(parents=True, exist_ok=True)
        probe = directory / f".write-probe-{os.getpid()}"
        with probe.open("x"):
            pass
        probe.unlink()
    server_args = prepare_server_args(argv + ["--api-key", key])
    from sglang.srt.entrypoints.http_server import launch_server
    launch_server(server_args)


if __name__ == "__main__":
    main()
