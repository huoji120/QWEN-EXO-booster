#!/usr/bin/env python3
"""CPU-only exact, private one-update gate for four independent Spark owners.

Run ``owner`` on each host with --{a,b}-{numerics,checkpoint,manifest,events,
provenance}, --rank N and --output owner-N.json; copy the coordinator's COMPLETE
manifest to each owner. Then run ``aggregate --reports owner-0.json ...
owner-3.json --output summary.json``. No checkpoint reassembly or CUDA calls.

Provenance JSON: {"source_sha256": frozen_source_archive_sha256, "flags": {...},
"parent": {"adapter_sha256": ..., "state_sha256": ...,
"resume_complete_sha256": null_or_sha256}}. Record actual launch flags, not
intended flags. Only explicitly --allow-flag NAME differences are admissible;
the same names apply to training.execution_memory_policy. All other training
metadata is exact. Source archives may differ: their digests are bound in the
report, not asserted equal. Provenance is an operator attestation, not source
execution attestation. A resumed parent must be identified by COMPLETE digest.

Train numerics use the existing native-pipeline-capacity-numerics-v1 schema,
with capacity_only=false. input must contain labels_sha256 and forward_output
{dtype, shape, sha256}; hash contiguous raw bytes, not float-converted values.
Only hashes, shapes, field paths, counts and timing/memory metadata leave this
program. Failures do not print tensors, labels, RNG values or loader exceptions.

Historical ready events without parent are accepted only with verified
provenance.launch_evidence: {launch_path, launch_sha256, mounts: {container_root:
host_root}, files: {argv_option: {path, before_sha256, after_sha256}}}. Files
cover original adapter/state, data, Think cache and every supplied order/source/
merge/weight manifest. --resume-directory identifies its physical COMPLETE.json.
The original launch.json is never rewritten; actual argv, canonical mount
resolution, before/after/current file digests and loaded parent progress are
checked. Both runs must supply launch evidence when either uses this route.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path, PurePosixPath
import re
import struct
import sys

import torch

CHUNK_BYTES = 4 * 1024 * 1024
REPORT_SCHEMA = "spark-exact-training-owner-v1"
AGES = ("parameter_step_offsets", "parameter_birth_steps", "parameter_inactive_steps")
INPUT_KEYS = ("sample_index", "example_index", "sample_hash", "tokens", "supervised_tokens",
              "input_sha256", "labels_sha256", "capacity_only", "synthetic_capacity_input")


class GateError(ValueError):
    pass


def require(value, code):
    if not value:
        raise GateError(code)


def sha_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def tensor_bytes(tensor):
    require(tensor.device.type == "cpu" and tensor.layout == torch.strided
            and tensor.is_contiguous() and not tensor.is_conj() and not tensor.is_neg(),
            "tensor_not_plain_contiguous_cpu")
    # reshape before view supports scalar Adam step tensors and bfloat16.
    return memoryview(tensor.detach().reshape(-1).view(torch.uint8).numpy())


def exact(a, b, path="root"):
    """Exact shape/dtype/raw-byte equality, including signed zero; bounded scratch."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        require(isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor), path + ":tensor_type")
        require(a.dtype == b.dtype and a.shape == b.shape, path + ":tensor_metadata")
        left, right = tensor_bytes(a), tensor_bytes(b)
        for offset in range(0, len(left), CHUNK_BYTES):
            require(left[offset:offset + CHUNK_BYTES] == right[offset:offset + CHUNK_BYTES],
                    path + ":tensor_bytes")
        return
    if isinstance(a, dict) and isinstance(b, dict):
        require(a.keys() == b.keys(), path + ":keys")
        for key in a:
            exact(a[key], b[key], f"{path}.{key}")
        return
    # JSON manifests normalize saved optimizer beta tuples into lists.
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        require(len(a) == len(b), path + ":length")
        for index, (left, right) in enumerate(zip(a, b)):
            exact(left, right, f"{path}[{index}]")
        return
    require(type(a) is type(b), path + ":type")
    if isinstance(a, float):
        require(struct.pack("!d", a) == struct.pack("!d", b), path + ":float_bytes")
    else:
        require(a == b, path + ":value")


def finite_tensor(tensor, path):
    require(isinstance(tensor, torch.Tensor), path + ":not_tensor")
    tensor_bytes(tensor)
    flat = tensor.detach().reshape(-1)
    count = max(1, CHUNK_BYTES // tensor.element_size())
    for offset in range(0, flat.numel(), count):
        require(bool(torch.isfinite(flat[offset:offset + count]).all()), path + ":nonfinite")


def finite_number(value, path, *, positive=False):
    require(type(value) in (int, float) and math.isfinite(value)
            and (value > 0 if positive else value >= 0), path + ":invalid_number")


def checkpoint_module():
    # The validator's geometry dependency belongs to this same frozen release.
    root = Path(__file__).resolve().parents[2] / "python"
    sys.path.insert(0, str(root))
    module = importlib.import_module("qwen_exo_booster.native_pipeline_checkpoint")
    require(Path(module.__file__).samefile(root / "qwen_exo_booster/native_pipeline_checkpoint.py"),
            "checkpoint_validator_source_mismatch")
    return module


def events(path, rank):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                require(row.get("rank") == rank, "event_rank")
                rows.append(row)
    wanted = ("assets_verified", "ready", "step_verified", "checkpoint_committed", "completed")
    result, positions = {}, []
    for name in wanted:
        found = [(index, row) for index, row in enumerate(rows) if row.get("event") == name]
        require(len(found) == 1, "event_count:" + name)
        positions.append(found[0][0])
        result[name] = found[0][1]
    require(positions == sorted(positions) and rows[-1].get("event") == "completed",
            "event_order")
    require(not any(row.get("event") in ("failed", "dataset_transferred") for row in rows),
            "failed_or_transferred_run")
    return result


def strip_event(row):
    return {key: value for key, value in row.items() if key not in ("event", "rank", "time")}


def compare_flags(a, b, allowed, path):
    require(isinstance(a, dict) and isinstance(b, dict), path + ":flags_type")
    changed = {}
    for key in a.keys() | b.keys():
        if key in allowed:
            if key not in a or key not in b or a[key] != b[key]:
                changed[key] = {"a_sha256": json_digest(a.get(key)), "b_sha256": json_digest(b.get(key))}
        else:
            require(key in a and key in b, path + ":flag_missing:" + key)
            exact(a[key], b[key], path + "." + key)
    return changed


def launch_options(argv):
    require(isinstance(argv, list) and argv and all(isinstance(arg, str) for arg in argv), "launch_argv")
    options, index = {}, 0
    while index < len(argv):
        token = argv[index]
        require(token.startswith("--") and token != "--", "launch_positional_argument")
        option, separator, value = token.partition("=")
        require(option not in options, "launch_duplicate_option")
        if not separator:
            if index + 1 < len(argv) and not argv[index + 1].startswith("--"):
                index += 1
                value = argv[index]
            else:
                value = True
        options[option] = value
        index += 1
    require(options.get("--mode") == "train" and options.get("--steps") == "1"
            and options.get("--export-numerics") is True
            and "--transfer-dataset" not in options, "launch_not_matched_single_update")
    return options


def mapped_path(container_path, mounts):
    require(isinstance(container_path, str), "launch_path_type")
    path = PurePosixPath(container_path)
    require(path.is_absolute() and str(path) == container_path and ".." not in path.parts, "launch_noncanonical_path")
    matches = []
    for container_root, host_root in mounts.items():
        root = PurePosixPath(container_root)
        require(root.is_absolute() and str(root) == container_root and ".." not in root.parts,
                "launch_noncanonical_mount")
        require(Path(host_root).is_absolute(), "launch_relative_host_mount")
        if path.is_relative_to(root):
            matches.append((len(root.parts), Path(host_root) / str(path.relative_to(root))))
    require(bool(matches), "launch_unmapped_path")
    return max(matches, key=lambda item: item[0])[1].resolve()


def verify_launch(provenance, ready, shard, validator):
    """Bind historical unmodified events to pinned, physical launch artifacts.

    launch_evidence contains launch_path/launch_sha256, container->host mounts,
    and files keyed by argv option. Each file has path/before_sha256/after_sha256;
    --resume-directory names its COMPLETE.json. Digests are recaptured here.
    Before/after captures are coordinator evidence, not inferred from events.
    """
    evidence = provenance["launch_evidence"]
    require(is_sha(evidence["launch_sha256"])
            and sha_file(evidence["launch_path"]) == evidence["launch_sha256"], "launch_receipt")
    launch = read_json(evidence["launch_path"])
    require(len(launch["hosts"]) == len(set(launch["hosts"])) == 4
            and len(launch["child_pids"]) == len(launch["container_names"]) == 4, "launch_topology")
    options = launch_options(launch["trainer_arguments"])
    parent = provenance["parent"]
    for option, key in (("--adapter-sha256", "adapter_sha256"), ("--state-sha256", "state_sha256")):
        require(options.get(option) == parent[key], "launch_original_hash:" + key)
    required = {"--initial-adapter", "--training-state", "--data", "--precomputed-think"}
    for option in ("--resume-directory", "--sample-order", "--precomputed-think-manifest",
                   "--precomputed-think-source", "--weight-manifest"):
        if option in options:
            required.add(option)
    require(set(evidence["files"]) == required, "launch_file_evidence_coverage")
    digests, physical = {}, {}
    for option in sorted(required):
        require(option in options, "launch_missing_file_argument")
        mapped = mapped_path(options[option], evidence["mounts"])
        if option == "--resume-directory":
            mapped = mapped / "COMPLETE.json"
        record = evidence["files"][option]
        require(Path(record["path"]).resolve() == mapped, "launch_file_mapping:" + option)
        digest = record["before_sha256"]
        require(is_sha(digest) and digest == record["after_sha256"] == sha_file(mapped),
                "launch_file_changed:" + option)
        digests[option] = digest
        physical[option] = mapped
    require(digests["--initial-adapter"] == parent["adapter_sha256"]
            and digests["--training-state"] == parent["state_sha256"], "launch_original_files")
    for option, training_key in (("--data", "prepared_sha256"),
                                 ("--precomputed-think", "precomputed_think_sha256"),
                                 ("--precomputed-think-source", "precomputed_think_source_sha256"),
                                 ("--precomputed-think-manifest", "precomputed_think_manifest_sha256"),
                                 ("--sample-order", "sample_order_sha256")):
        if option in digests:
            require(digests[option] == shard["training"][training_key], "launch_training_digest:" + option)
    for option, hash_option in (("--precomputed-think", "--precomputed-think-sha256"),
                                ("--sample-order", "--sample-order-sha256"),
                                ("--weight-manifest", "--weight-manifest-sha256")):
        if option in digests:
            require(options.get(hash_option) == digests[option], "launch_option_digest:" + option)
    if "--resume-directory" in options:
        require(digests["--resume-directory"] == parent["resume_complete_sha256"], "launch_resume_digest")
        previous = read_json(physical["--resume-directory"])
        validator._validate_manifest(previous)
        exact(previous["source"], {key: parent[key] for key in ("adapter_sha256", "state_sha256")}, "launch_parent.source")
        exact(previous["global_parameter_names"], shard["global_parameter_names"], "launch_parent.parameters")
        exact(previous["rank_parameter_names"][shard["rank"]], shard["parameter_names"], "launch_parent.ownership")
    else:
        require(parent["resume_complete_sha256"] is None, "launch_unexpected_resume_parent")
        previous = torch.load(physical["--training-state"], map_location="cpu", mmap=True, weights_only=True)
    progress = previous["progress"]
    require(progress["optimizer_step"] == ready["optimizer_step"]
            and progress["next_sample_index"] == ready["cursor"]
            and progress["optimizer_session_step"] + 1 == shard["progress"]["optimizer_session_step"],
            "launch_parent_progress")
    return {"launch_sha256": evidence["launch_sha256"], "argv_sha256": json_digest(launch["trainer_arguments"]),
            "files": digests,
            "flags": {key[2:].replace("-", "_"): value for key, value in options.items()}}


def load_run(paths, rank, validator, expected_parameters):
    manifest = read_json(paths["manifest"])
    validator._validate_manifest(manifest)
    require(manifest["world_size"] == 4 and len(manifest["global_parameter_names"]) == expected_parameters,
            "world_or_parameter_count")
    receipt = manifest["shards"][rank]
    require(Path(paths["checkpoint"]).stat().st_size == receipt["bytes"]
            and sha_file(paths["checkpoint"]) == receipt["sha256"], "checkpoint_receipt")
    shard = torch.load(paths["checkpoint"], map_location="cpu", mmap=True, weights_only=True)
    validator._validate_shard(shard)
    require(shard["rank"] == rank and shard["world_size"] == 4, "shard_rank")
    exact(shard["parameter_names"], manifest["rank_parameter_names"][rank], "manifest.ownership")
    for key in ("adapter_metadata", "global_parameter_names", "global_optimizer_groups", "training"):
        exact(shard[key], manifest[key], "manifest." + key)
    exact(validator._source_identity(shard["source"]), manifest["source"], "manifest.source")
    for key, value in shard["progress"].items():
        if key in AGES:
            exact({name: item for name, item in value.items() if name in shard["parameter_names"]},
                  {name: item for name, item in manifest["progress"][key].items()
                   if name in shard["parameter_names"]}, "manifest.progress." + key)
        else:
            exact(value, manifest["progress"][key], "manifest.progress." + key)
    require(len(shard["rng"]["torch_cuda"]) == 1, "missing_single_gpu_rng")
    numerics = torch.load(paths["numerics"], map_location="cpu", mmap=True, weights_only=True)
    require(numerics.get("schema") == "native-pipeline-capacity-numerics-v1"
            and numerics.get("capacity_only") is False, "not_real_training_export")
    exact(numerics["source"], shard["source"], "export.source")
    exact(numerics["parameters"], shard["adapter"], "export.next_adapter")
    require(set(numerics["gradients"]) <= set(shard["parameter_names"]), "gradient_ownership")
    for name, gradient in numerics["gradients"].items():
        require(gradient.dtype == shard["adapter"][name].dtype
                and gradient.shape == shard["adapter"][name].shape, "gradient_shape_dtype:" + name)
        finite_tensor(gradient, "gradient." + name)
    for key in ("loss", "gradient_norm"):
        finite_number(numerics[key], key)
    inp = numerics["input"]
    require(all(key in inp for key in INPUT_KEYS), "input_binding_missing")
    require(inp["capacity_only"] is False and inp["synthetic_capacity_input"] is False,
            "synthetic_sample")
    for key in ("sample_hash", "input_sha256", "labels_sha256"):
        require(is_sha(inp[key]), "input_digest:" + key)
    for key in ("sample_index", "example_index", "tokens", "supervised_tokens"):
        require(type(inp[key]) is int and inp[key] >= 0, "input_integer:" + key)
    require(0 < inp["supervised_tokens"] < inp["tokens"], "input_supervision")
    forward = inp["forward_output"]
    require(set(forward) == {"dtype", "shape", "sha256"} and is_sha(forward["sha256"])
            and forward["dtype"] in ("torch.bfloat16", "torch.float32", "torch.float16")
            and isinstance(forward["shape"], list) and len(forward["shape"]) > 0
            and all(type(n) is int and n > 0 for n in forward["shape"]), "forward_fingerprint")
    ev = events(paths["events"], rank)
    ready, step, commit = (ev[name] for name in ("ready", "step_verified", "checkpoint_committed"))
    require(ready["mode"] == ev["completed"]["mode"] == "train", "event_train_mode")
    require(ready["optimizer_step"] + 1 == shard["progress"]["optimizer_step"] == commit["optimizer_step"]
            and ready["cursor"] == inp["sample_index"]
            and shard["progress"]["next_sample_index"] == inp["sample_index"] + 1, "single_update_progress")
    require(shard["progress"]["accepted_example_indices"][-1] == inp["example_index"], "accepted_example")
    require(ready["owned_parameters"] == len(shard["parameter_names"]), "ready_ownership")
    for key in INPUT_KEYS + ("forward_output",):
        exact(inp[key], step[key], "step.input." + key)
    exact(numerics["loss"], step["loss"], "step.loss")
    exact(numerics["gradient_norm"], step["gradient_norm_before_clip"], "step.norm")
    require(step["full_backward"] is True and step["optimizer_update_performed"] is True
            and step["active_parameters"] == len(numerics["gradients"])
            and step["inactive_parameters"] + step["active_parameters"] == len(shard["parameter_names"]),
            "step_activity")
    require(commit["complete_sha256"] == sha_file(paths["manifest"]), "commit_manifest_hash")
    exact(commit["shards"], manifest["shards"], "commit.shards")
    timing = {key: step[key] for key in ("seconds", "forward_seconds", "backward_seconds")}
    timing["run_seconds_including_checkpoint"] = ev["completed"]["seconds"]
    for key, value in timing.items():
        finite_number(value, key, positive=True)
    require(isinstance(step["memory"], dict) and step["memory"], "memory_missing")
    for key, value in step["memory"].items():
        finite_number(value, "memory." + key)
    provenance = read_json(paths["provenance"])
    require(is_sha(provenance["source_sha256"]) and isinstance(provenance["flags"], dict)
            and bool(provenance["flags"]), "source_flags_missing")
    parent = provenance["parent"]
    require(set(parent) == {"adapter_sha256", "state_sha256", "resume_complete_sha256"}
            and (parent["resume_complete_sha256"] is None or is_sha(parent["resume_complete_sha256"])),
            "parent_schema")
    for key in ("adapter_sha256", "state_sha256"):
        require(is_sha(parent[key]) and parent[key] == shard["source"][key], "parent." + key)
    launch = verify_launch(provenance, ready, shard, validator) if "launch_evidence" in provenance else None
    if "parent" in ready:
        exact(ready["parent"], parent, "ready.parent")
    else:
        require(launch is not None, "missing_runtime_parent_or_verified_launch")
    return {"manifest": manifest, "shard": shard, "numerics": numerics, "events": ev,
            "provenance": provenance, "timing": timing, "memory": step["memory"], "launch": launch,
            "receipts": {key: sha_file(path) for key, path in paths.items()}}


def compare_owner(a_paths, b_paths, rank, allowed=(), expected_parameters=49400):
    require(type(rank) is int and 0 <= rank < 4, "rank")
    validator = checkpoint_module()
    a = load_run(a_paths, rank, validator, expected_parameters)
    b = load_run(b_paths, rank, validator, expected_parameters)
    exact(a["provenance"]["parent"], b["provenance"]["parent"], "parent")
    flag_changes = compare_flags(a["provenance"]["flags"], b["provenance"]["flags"], set(allowed), "flags")
    require((a["launch"] is None) == (b["launch"] is None), "launch_evidence_pair_required")
    launch_changes = (compare_flags(a["launch"]["flags"], b["launch"]["flags"], set(allowed), "launch.flags")
                      if a["launch"] is not None else {})
    for key in ("parameters", "gradients", "loss", "gradient_norm", "input"):
        exact(a["numerics"][key], b["numerics"][key], "numerics." + key)
    for key in ("adapter", "optimizer", "rng", "progress", "parameter_names",
                "global_parameter_names", "global_optimizer_groups", "adapter_metadata"):
        exact(a["shard"][key], b["shard"][key], "checkpoint." + key)
    ta, tb = (dict(run["shard"]["training"]) for run in (a, b))
    policy_changes = compare_flags(ta.pop("execution_memory_policy"), tb.pop("execution_memory_policy"),
                                   set(allowed), "execution_memory_policy")
    exact(ta, tb, "training")
    exact(strip_event(a["events"]["assets_verified"]), strip_event(b["events"]["assets_verified"]), "assets")
    exact({key: value for key, value in strip_event(a["events"]["ready"]).items() if key != "parent"},
          {key: value for key, value in strip_event(b["events"]["ready"]).items() if key != "parent"}, "ready")
    inp = {key: a["numerics"]["input"][key] for key in INPUT_KEYS}
    common = {"input": inp, "parent": a["provenance"]["parent"],
              "expected_parameters": expected_parameters, "allowed_flags": sorted(set(allowed)),
              "global_active_parameters": a["events"]["step_verified"]["global_active_parameters"],
              "global_names_sha256": json_digest(a["shard"]["global_parameter_names"])}
    exact(common["global_active_parameters"], b["events"]["step_verified"]["global_active_parameters"], "active_count")
    for side, run in (("a", a), ("b", b)):
        common[side] = {"manifest_sha256": run["receipts"]["manifest"],
                        "provenance_sha256": run["receipts"]["provenance"],
                        "source_sha256": run["provenance"]["source_sha256"],
                        "assets_sha256": json_digest(strip_event(run["events"]["assets_verified"]))}
        common[side]["launch"] = (None if run["launch"] is None else
                                  {key: value for key, value in run["launch"].items() if key != "flags"})
    return {"schema": REPORT_SCHEMA, "passed": True, "rank": rank, "world_size": 4,
            "common": common, "owned_parameters": len(a["shard"]["parameter_names"]),
            "active_parameters": len(a["numerics"]["gradients"]),
            "forward_output": a["numerics"]["input"]["forward_output"],
            "loss": a["numerics"]["loss"], "gradient_norm": a["numerics"]["gradient_norm"],
            "flag_changes": flag_changes, "policy_changes": policy_changes, "launch_flag_changes": launch_changes,
            "runs": {side: {"receipts": run["receipts"], "timing": run["timing"], "memory": run["memory"]}
                     for side, run in (("a", a), ("b", b))}}


def aggregate(reports):
    require(len(reports) == 4 and sorted(report["rank"] for report in reports) == list(range(4)), "four_unique_owners")
    reports = sorted(reports, key=lambda report: report["rank"])
    first = reports[0]
    for report in reports:
        require(report["schema"] == REPORT_SCHEMA and report["passed"] is True and report["world_size"] == 4,
                "owner_not_passed")
        for key in ("common", "loss", "gradient_norm", "flag_changes", "policy_changes", "launch_flag_changes"):
            exact(first[key], report[key], "owners." + key)
    require(sum(report["owned_parameters"] for report in reports) == first["common"]["expected_parameters"],
            "global_parameter_coverage")
    require(sum(report["active_parameters"] for report in reports) == first["common"]["global_active_parameters"],
            "global_gradient_coverage")
    totals = {}
    for side in ("a", "b"):
        timing = [report["runs"][side]["timing"] for report in reports]
        memory = [report["runs"][side]["memory"] for report in reports]
        for item in timing + memory:
            for key, value in item.items():
                finite_number(value, key)
        require(all(item.keys() == timing[0].keys() for item in timing)
                and all(item.keys() == memory[0].keys() for item in memory), "metric_keys")
        totals[side] = {"timing_max_seconds": {key: max(item[key] for item in timing) for key in timing[0]},
                        "timing_sum_rank_seconds": {key: sum(item[key] for item in timing) for key in timing[0]},
                        "memory_max_owner": {key: max(item[key] for item in memory) for key in memory[0]},
                        "memory_sum_owners": {key: sum(item[key] for item in memory) for key in memory[0]}}
    elapsed_a = totals["a"]["timing_max_seconds"]["seconds"]
    elapsed_b = totals["b"]["timing_max_seconds"]["seconds"]
    require(elapsed_b > 0, "zero_elapsed")
    return {"schema": "spark-exact-training-four-rank-v1", "passed": True,
            "common": first["common"], "owners": reports, "performance": totals,
            "step_speedup_max_rank": elapsed_a / elapsed_b,
            "timing_note": "Maximum owner time is a proxy, not synchronized distributed wall time; rank sums are resource time."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    owner = sub.add_parser("owner")
    owner.add_argument("--rank", type=int, required=True)
    owner.add_argument("--expected-parameters", type=int, default=49400)
    owner.add_argument("--allow-flag", action="append", default=[])
    for side in ("a", "b"):
        for name in ("numerics", "checkpoint", "manifest", "events", "provenance"):
            owner.add_argument(f"--{side}-{name}", required=True)
    summary = sub.add_parser("aggregate")
    summary.add_argument("--reports", nargs=4, required=True)
    for command in (owner, summary):
        command.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "owner":
            paths = [{name: getattr(args, f"{side}_{name}")
                      for name in ("numerics", "checkpoint", "manifest", "events", "provenance")}
                     for side in ("a", "b")]
            report = compare_owner(*paths, args.rank, args.allow_flag, args.expected_parameters)
        else:
            report = aggregate([read_json(path) for path in args.reports])
            report["owner_report_sha256"] = [sha_file(path) for path in args.reports]
    except Exception as exc:
        # Arbitrary loader/validation exception messages can contain private content.
        report = {"schema": REPORT_SCHEMA if args.command == "owner" else "spark-exact-training-four-rank-v1",
                  "passed": False, "error": str(exc) if isinstance(exc, GateError) else type(exc).__name__}
    # Exclusive receipt creation preserves previous failures and prevents silent overwrite.
    with Path(args.output).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": report["passed"], "schema": report["schema"]}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
