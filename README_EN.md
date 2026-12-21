<div align="center">
  <img src="assets/logo.png" alt="QWEN-EXO" width="76">
  <h1>QWEN-EXO booster</h1>
  <p>Qwen inference, server-side memory and training tools for long-running agents.</p>
  <p><a href="README.md">简体中文</a> · <strong>English</strong></p>
  <img src="banner.png" alt="QWEN-EXO booster" width="640">
</div>

Built on SGLang, with OpenAI-compatible APIs, a file-based knowledge store, reflection/work memory and an observable console. The general server supports Linux CUDA and Apple Silicon MLX; use WSL on Windows. The separate [local IQ3_S path](#local-iq3_s) runs on native Windows too.

[Quick start](#quick-start) · [Console and API](#console-and-api) · [Training](#training) · [Documentation](#documentation)

## Features

- **On-demand knowledge**: files stay on the server. BM25 offers short hints; the model uses `qwen_exo_memory_search` / `read` to fetch relevant passages instead of automatically inserting entire documents on every turn.
- **Reflection and work memory**: derive evidence-linked lessons from actual trajectories, maintain notes, and consolidate duplicate or stale entries. External memory is not model-weight training.
- **Access isolation**: shared, private, private-only and explicitly authorized super-read modes. Public proxies must preserve each caller's actual API key.
- **Agent protocols and observability**: separate reasoning, tool calls and final answers; inspect memory calls, retained sessions and attention diagnostics, with an OpenAI-compatible compaction endpoint.
- **Inference and training**: model-specific MTP/DFLASH, native LoRA and GPU-first host KV, plus four-DGX 256K GRPO code. Training is disabled by default.

The earlier Q×K / Tensor Bank retrieval stack has been retired. Current memory retrieval uses files, lexical search and model-directed reads.

<details>
<summary>Console screenshots</summary>

![Knowledge base](images/1.png)
![Reflection Memory](images/2.png)

</details>

## Quick start

```bash
git clone https://github.com/huoji120/QWEN-EXO-booster.git
cd QWEN-EXO-booster
```

### Local IQ3_S

The [standalone launcher](scripts/qwen_exo/launch_local.py) targets x64 PCs with a discrete NVIDIA GPU (Windows/Linux, SM75+) and native Apple Silicon Macs (macOS 15+). Use a trusted local [Strata](https://github.com/Niko1221/Strata) checkout, its `terminal/requirements.txt` Python environment and a `flash_next` CUDA or Metal engine, with its component manifest, `BUILD.json` or CMake build directory. This path targets Strata 0.2.35 sources and has not been validated against the custom model yet.

```powershell
python scripts/qwen_exo/launch_local.py --low-resource --strata-root F:\project\Strata --model-path D:\models\duckgpt-IQ3_S-00001-of-00002.gguf --engine-path F:\project\Strata\build\Release\strata.exe
```

```bash
# Linux x64 / NVIDIA
python3 scripts/qwen_exo/launch_local.py --low-resource --strata-root ../Strata --model-path ~/Models/duckgpt-IQ3_S-00001-of-00002.gguf --engine-path ../Strata/build/strata --context-length 65536 --kv-offload on --kv-resident 8192

# macOS / Apple Silicon
python3 scripts/qwen_exo/launch_local.py --low-resource --strata-root ../Strata --model-path ~/Models/duckgpt-IQ3_S-00001-of-00002.gguf --engine-path ../Strata/engine/build-metal/strata
```

Native Windows and Linux x64 accept `--kv-offload auto|on|off`. Auto streams when the context exceeds the GPU window (4096 under `--low-resource`). `--kv-resident 8192` explicitly requests a window, at least 4096, divisible by four and smaller than the context. The full INT8 KV lives in pinned RAM; the window, indexer and GDN state still need VRAM. Host KV is budgeted before experts (about 1.75/3.5 GiB reserved at 128K/256K). Insufficient host space is rejected rather than silently truncating context. Check `engine.kv_resident` in `/metrics` after launch. No CUDA host streaming under WSL; Metal uses unified memory. `--ram-budget-gib 0` disables the host expert pool, not KV reservations.

- Use **stock Strata with a merged Flash-Next IQ3_S GGUF**, or the **adapter engine with an unmerged IQ3_S base and a separate `.qxl`**. Keep the tokenizer and chat template. Use the Strata `qwen/IQ3_S` mixed expert layout, or IQ3_S routed gate/up with IQ4_NL or Q8_0 down throughout. Prefer a complete trunk in shard one and PLE alone in shard two; an FP8 table needs Strata I8 packing with `strata.ple.scale`. No downloads or requantization.
- `--plan-only` reads headers and estimates budgets; `--prepare-only` builds the private cache. Neither starts a server or needs `--engine-path`. `--low-resource` defaults to an 8192-token context with smaller prompt buffers and no idle-session pool. `--context-length` is bounded by the model and 262144, not a guarantee of fit. CUDA uses the first visible GPU, with automatic VRAM expert caching and a host expert pool capped by `--ram-budget-gib` (0 means GPU + SSD). Low-resource Metal streams under the native unified-memory budget.
- Keep `--cache-dir` on a local SSD outside both checkouts. `--contiguous-experts` trades an extra expert-sized disk copy for fewer random reads. Metal also repacks a trunk spread across shards. `--expert-profile` accepts a complete 48×512 Strata STRP or Basalt v1 ranking, not a `.basalt` model.
- Single-slot text serving on `127.0.0.1:30000` only (`--port`), model `duckgpt`, Strata `/v1/chat/completions` and `/v1/responses`. Optionally set `STRATA_API_KEY`. No SGLang, MLX, online memory, RK Loop, MTP or QWEN-EXO-specific reasoning controls.

#### Standalone LoRA (experimental)

Distribute the `.qxl` and matching engine separately from the public **unmerged** IQ3_S base. Stock `--loop-adapter` cannot apply routed v7 projections. Prepare a separate source tree from a local Strata Git clone containing `1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2`; this leaves the original checkout intact. Use CMake 3.24+ and a C++20 toolchain (VS 2022 and CUDA 12.8 recommended on Windows). Run from QWEN-EXO:

```bash
# Windows / Linux NVIDIA
python scripts/qwen_exo/prepare_local_engine.py --strata-root ../Strata --output ../Strata-QEXO --backend cuda
cmake -S ../Strata-QEXO/engine -B ../Strata-QEXO/build -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native -DSTRATA_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build ../Strata-QEXO/build --config Release --target strata

# Instead on Mac, with METAL_CPP pointing to the metal-cpp headers
python3 scripts/qwen_exo/prepare_local_engine.py --strata-root ../Strata --output ../Strata-QEXO --backend metal
cmake -S ../Strata-QEXO/engine/metal -B ../Strata-QEXO/build -DMETAL_CPP_DIR="$METAL_CPP" -DCMAKE_BUILD_TYPE=Release
cmake --build ../Strata-QEXO/build --target strata
```

Publisher: get trusted SHA-256 values for each GGUF or compute them with the first command. Run the second on a host with the native v7 inference profile, repeating `--base-sha256` in shard order. The adapter contains digests and layers 16–47 shared rank32, QSA/GDN rank16 and routed rank8 (two rank4 blocks) projections only. No base weights, training state or local paths. Default FP32; `--routed-dtype bf16` reduces routed storage with rounding.

```bash
python scripts/qwen_exo/launch_local.py --model-path "$GGUF" --plan-only --hash-base
python scripts/qwen_exo/export_local_lora.py --profile "$PROFILE" --adapter-sha256 "$ADAPTER_SHA256" --base-sha256 "$SHARD1_SHA256" --base-sha256 "$SHARD2_SHA256" --output /mnt/export/duckgpt.qxl
```

Client: set `ENGINE` to `build/strata` or Windows `build/Release/strata.exe`. Keep the modified shaders on Mac. Every launch reads and verifies the adapter and all shards including PLE, adding cold-start I/O. `--plan-only` checks headers only. Restart to change adapters.

```bash
python scripts/qwen_exo/launch_local.py --strata-root ../Strata-QEXO --model-path "$GGUF" --engine-path "$ENGINE" --lora "$ADAPTER_QXL" --low-resource
```

One device, one text session, no rotated bases. CUDA shares pinned routed projections with the CPU; Metal uses unified memory. Routed storage is 4.69 GiB FP32 or 2.34 GiB BF16, plus dense projections and runtime costs. Verifier windows handle both prompt and decode, trading prompt throughput for identical adapter coverage. File identity does not establish quality parity with the NVFP4 training base.

#### Offline native Flash-Next LoRA merge

Use the QWEN-EXO Python environment on a machine with all bound files. `--profile` is the inference directory declaring `qwen_exo_native_mid_lora`, not the training shards. The first command estimates storage; only the second writes to a new directory. Pin the adapter SHA-256 from its verified receipt.

```bash
python scripts/qwen_exo/merge_flash_next_lora.py --profile "$PROFILE"
python scripts/qwen_exo/merge_flash_next_lora.py --profile "$PROFILE" --adapter-sha256 "$ADAPTER_SHA256" --output /mnt/export/flash-next-merged --write
```

The CPU exporter decodes one projection at a time, merges independent v7 rank blocks in FP32, retains vision and MTP, and materializes the selected per-row or global-scale PLE. No original weights are changed or runtime LoRA retained. Native RoPE is the default; `--rope profile` keeps serving YaRN. `--shard-mib` defaults to 2048 without splitting a tensor. The receipt includes target coverage, changed element counts after BF16 rounding and shard digests. This is input to a later IQ3_S calibration and quantization step, **not** a GGUF to pass to the local launcher. Runtime LoRA is not guaranteed bit-identical.

### Linux / CUDA

Prepare a compatible local checkpoint, driver and CUDA environment. The build script also runs GPU preflight checks; it is not CPU-only:

```bash
bash scripts/qwen_exo/build_image.sh
```

Deployment entrypoints:

- [Docker launcher](scripts/qwen_exo/launch_js4090.sh)
- [Native launcher for an existing Python environment](scripts/qwen_exo/launch_native_js4090.sh)
- [Detailed model and Flash-Next configuration](docs/reference.en.md#qwen38-flash-next-nvfp4-isolated-single-gpu-path)

These launchers default to a single RTX PRO 6000 Blackwell reference configuration, **not universal defaults for every Qwen model or GPU**. Persisted managed settings can override script defaults; check model paths, PLE, quantization, context and memory budgets together. `docker/compose.yaml` is an upstream SGLang example, not a ready-to-use QWEN-EXO deployment.

### Apple Silicon / MLX

```bash
bash scripts/qwen_exo/install_mlx.sh
export QWEN_EXO_MODEL_PATH=/path/to/compatible-qwen-model
export QWEN_EXO_DATA_PATH=/path/to/qwen-exo-runtime
bash scripts/qwen_exo/launch_mlx.sh
```

CUDA and MLX have different model, cache and acceleration options. Do not copy platform-specific settings unchanged.

## Console and API

The console is intended for local administration at `http://127.0.0.1:30000/qwen-exo/`. Use an SSH tunnel for remote access instead of exposing management endpoints:

```bash
ssh -N -L 30000:127.0.0.1:30000 <user>@<gpu-host>
```

Pages cover chat, knowledge, reflections, request traces, attention diagnostics, retained sessions, model catalog, API keys and settings.

OpenAI-compatible request example. Set `QWEN_EXO_API_KEY` to a key issued by the console; use the model name advertised by your server:

```bash
curl --no-buffer http://127.0.0.1:30000/v1/responses \
  -H "Authorization: Bearer ${QWEN_EXO_API_KEY}" \
  -H 'Content-Type: application/json' \
  -d '{"model":"duckgpt","input":"Hello","stream":true,"max_output_tokens":256}'
```

## Common runtime controls

| Setting | Purpose |
|---|---|
| `QWEN_EXO_MEMORY_ENABLED=0` | Disable hosted memory after restart; preserve ordinary history and fixed LoRA |
| `QWEN_EXO_SM120_MTP_ENABLED=0/1` | Toggle MTP for marked SM120 models; requires restart |
| `QWEN_EXO_KV_CACHE_DTYPE` | KV precision, independent of model-weight quantization; native Qwen4 host KV supports FP8/NVFP4 |
| `SGLANG_QWEN4_GPU_KV_TOKENS=0` | Derive the GPU/host split from the startup memory budget; positive values override automatic sizing |

Automatic sizing reserves runtime headroom rather than consuming every free byte. Existing host rows do not automatically migrate back to GPU. Read the current boot's allocation logs for actual capacity.

## Training

Four DGX Spark hosts, one GPU each, using **Ulysses CP4 + ZeRO-1**. Defaults to four rollouts per task and **262,144 tokens per complete trajectory**, including inputs, outputs and tool observations.

| Entrypoint | Default behavior |
|---|---|
| `scripts/qwen_exo/prepare_dgx_grpo.py` | Validate and prepare a batch on CPU |
| `scripts/qwen_exo/train_dgx_grpo.py` | CPU validation only; no training |
| `scripts/qwen_exo/launch_dgx_grpo.py` | Print a four-host plan; no remote connections |

Supports complete v6/v7 Attention/GDN + Shared/Routed LoRA. Requires actual sampled token IDs, old log-probabilities, independent rewards and a fixed reference adapter. Training requires explicit authorization. **CPU checks do not establish four-GPU 256K capacity, sampling-probability parity or task quality.** See the [four-DGX GRPO contract and commands](docs/native_dgx_grpo_rollouts.md).

## Documentation

- [Four-DGX GRPO: data, launch, checkpoints and verification boundaries](docs/native_dgx_grpo_rollouts.md)
- [Detailed configuration and historical acceptance records (Chinese)](docs/reference.zh-CN.md)
- [Detailed reference and historical records (English)](docs/reference.en.md)
- [Runtime source](python/qwen_exo_booster/) · [Launch and validation scripts](scripts/qwen_exo/) · [Console source](frontend/qwen-exo/)

Long configuration notes and experimental records from the previous README are retained in the archives. Historical measurements do not guarantee current performance; memory hits, attention weights or a single successful run do not establish improved model capabilities.

## Development and license

Run relevant CPU-side checks by module under `test/registered/qwen_exo/`; hide GPUs for GRPO checks. Build the console with:

```bash
cd frontend/qwen-exo
npm ci
npm run build
```

Apache-2.0. Built on [SGLang](https://github.com/sgl-project/sglang).
