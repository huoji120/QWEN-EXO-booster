<div align="center">
  <img src="assets/logo.png" alt="QWEN-EXO" width="76">
  <h1>QWEN-EXO booster</h1>
  <p>Qwen inference, server-side memory and training tools for long-running agents.</p>
  <p><a href="README.md">简体中文</a> · <strong>English</strong></p>
  <img src="banner.png" alt="QWEN-EXO booster" width="640">
</div>

Built on SGLang, with OpenAI-compatible APIs, a file-based knowledge store, reflection/work memory and an observable console. Supports Linux CUDA and Apple Silicon MLX; use WSL on Windows. Model, quantization and hardware compatibility must be checked separately.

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
