<div align="center">
  <img src="assets/logo.png" alt="QWEN-EXO" width="76">
  <h1>QWEN-EXO booster</h1>
  <p><a href="README.md">简体中文</a> · <strong>English</strong></p>
  <img src="banner.png" alt="QWEN-EXO booster" width="640">
</div>

| Edition | Use it for | Open after launch |
| --- | --- | --- |
| [QWEN-EXO Server](#server) | Shared deployments, knowledge, persistent memory, API keys and training | [Admin console](http://127.0.0.1:30000/qwen-exo/) |
| [Local · cyberduck-mini](#local) | Running IQ3_S with LoRA on your PC or Mac, with Pi, OMP or your own app | [Chat](http://127.0.0.1:30000/) · [Monitor](http://127.0.0.1:30000/#monitor) |

Both editions run independently and expose OpenAI-compatible APIs. Both default to port `30000`. When running both on one host, pass `--port 30001` to Local and update its clients accordingly.

```bash
git clone https://github.com/huoji120/QWEN-EXO-booster.git
cd QWEN-EXO-booster
```

<a id="server"></a>
## QWEN-EXO Server

Server provides on-demand access to a file-based knowledge store, working and reflection memory, shared and private access, request traces and attention diagnostics. Manage models, sessions, API keys and inference settings in the console.

**Server base model**: [NVIDIA Qwen3.8-Flash-Next NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4). Server uses native LoRA adapters. The `.qxl` files below require the specified IQ3_S base for Local.

**Linux / CUDA**: install the driver and Docker, prepare a compatible local checkpoint and adjust both directories below. The scripts target a single RTX PRO 6000 Blackwell. See [deployment settings](docs/reference.en.md#quickstart) for other configurations.

```bash
export QWEN_EXO_MODEL_PATH=/srv/models/qwen
export QWEN_EXO_DATA_PATH=/srv/qwen-exo
bash scripts/qwen_exo/build_image.sh
bash scripts/qwen_exo/launch_js4090.sh
```

- Use the [native launcher](scripts/qwen_exo/launch_native_js4090.sh) with an existing Python environment. The Apple Silicon server has separate MLX [install](scripts/qwen_exo/install_mlx.sh) and [launch](scripts/qwen_exo/launch_mlx.sh) scripts.
- The [console](docs/reference.en.md#console) listens on loopback by default. Use an SSH tunnel for remote administration. Clients use a console-issued key and a model ID from `/v1/models`.
- DGX Spark (GB10 / SM121, aarch64): `build_image.sh` selects the aarch64 base image automatically. With a model profile bound through `qwen_exo_native_mid_lora`, start with `scripts/qwen_exo/launch_dgx_spark.sh`, which enables the SM121 kernel candidates and the experimental RK Loop ×2; it still listens on loopback by default.
- [DGX Spark inference tuning skill](.claude/skills/gb10-inference/SKILL.md) (Chinese): measure a single-node baseline, then optionally split the INT8 output head across two nodes. Covers 500K context, MTP, draft FP8 MoE tuning, bitwise CUDA Graph checks, benchmarks and rollback.
- [Training on four DGX Spark hosts](docs/native_dgx_grpo_rollouts.md) covers 256K GRPO data, launch and checkpoints. Starting inference does not start training.

<a id="local"></a>
## Local · cyberduck-mini

Local serves one text session with tool calls, Chat Completions and Responses. It uses the [in-tree CUDA / Metal engine](local/) and runs independently of Server. Clients manage chat history. The knowledge store, cross-session memory and admin console belong to Server.

### 1. Choose your hardware

| Platform | Recommendation | Notes |
| --- | --- | --- |
| Windows / Linux x64 | RTX 4080 16 GB, 128 GB RAM, NVMe SSD | Tested on Windows. Requires an SM75+ NVIDIA discrete GPU. Try `--low-resource` when memory is tight. |
| Apple Silicon, macOS 15+ | **128 GB unified memory**, fast internal SSD | 64 GB is the suggested starting point for experimentation. Expect SSD streaming on 64 and 96 GB machines. |

**Untested on Mac hardware. Compatibility issues are possible; be prepared to diagnose and fix them yourself.** At 262,144 tokens with FP32 LoRA and MTP, the estimated resident working set is about 71 GiB. Use `--plan-only` to check the plan on your Mac. Allow at least 120 GB of free disk space for weights, the proposer and cache, or 175 GB for the full edition.

### 2. Download the IQ3_S base and cyberduck-mini weights

Get **both unmerged IQ3_S shards** from [Qwen3.8-Flash-Next GSQ-RCO on ModelScope](https://www.modelscope.cn/models/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF). Keep their original filenames in one directory, such as `D:/models` on Windows or `~/models` on Linux and macOS.

| File | Size |
| --- | ---: |
| [Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf](https://www.modelscope.cn/models/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/6ac9406afe74db316b11a3865a3382c7bedbcf34/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf) | 54.82 GB |
| [Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf](https://www.modelscope.cn/models/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/6ac9406afe74db316b11a3865a3382c7bedbcf34/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf) | 28.80 GB |

**LoRA and trained PLE**: [download cyberduck-mini-preview from ModelScope](https://www.modelscope.cn/models/huoji120/cyberduck-mini-preview). For inference with QWEN-EXO Local, choose **one** adapter and save it alongside both GGUF shards. If the repository is private, sign in with an account that has access.

| Edition | Download | Additional size |
| --- | --- | ---: |
| Standard (recommended) | `DuckGPT-9218-FP32.qxl` | 5.14 GB |
| Lightweight | `DuckGPT-9218-BF16.qxl` | 2.63 GB |
| Full | Standard plus `DuckGPT-9218-PLE-FP8/`; pass `--ple-dir` at launch | 57.62 GB |

Alternatively, run these commands **in the directory containing the GGUF shards** to download the standard edition. For the lightweight edition, replace `FP32` with `BF16` in both download and launch commands.

```bash
python -m pip install -U modelscope
modelscope login
modelscope download huoji120/cyberduck-mini-preview --local-dir . --include "DuckGPT-9218-FP32.qxl"
```

For the full edition, also download the portable manifest and all 128 shards (about 52.48 GB):

```bash
modelscope download huoji120/cyberduck-mini-preview --local-dir . --include "DuckGPT-9218-PLE-FP8/native-ple.portable.json" "DuckGPT-9218-PLE-FP8/table/*.safetensors"
```

Return to the code repository root to build and launch.

FP32 file SHA-256: `942a3f7d9a722777541e10e900b2843f3706f2ec19d9e713949c7016ba7c1ad0`. Owners of a native v7 profile can [export a QXL](scripts/qwen_exo/export_local_lora.py). To use the base alone, omit `--lora` and its path. Changing the API model name alone does not load the adapter.

### 3. Install the Local engine

**Windows x64 prebuilt**: use 64-bit Python 3.11+, an AVX2 CPU and an NVIDIA driver compatible with CUDA 12.8. Run from the repository root:

```powershell
python -m pip install -r local/terminal/requirements-win-cuda.txt
python scripts/qwen_exo/build_local.py --prebuilt
```

The first command installs Python dependencies and NVIDIA runtime libraries. The second downloads and verifies the engine from [GitHub Releases](https://github.com/huoji120/QWEN-EXO-booster/releases/tag/local-win64-cu128-eec21bf3a5). No Visual Studio, CMake or CUDA Toolkit is required. For offline installation, pass the downloaded ZIP path to `--prebuilt`. Existing local builds are preserved.

The package includes native kernels for SM75, 80, 86, 89, 90 and 120. Windows testing covers the RTX 4080 (SM89) and the RTX 5080 Laptop GPU (SM120) in low-resource mode. If long prompts cause problems on RTX 50 series GPUs, build from source with CUDA 13+.

**Windows / Linux source build**: install Python 3.11+, CMake 3.24+, Ninja, CUDA 12.8+ and a C++20 toolchain. Use VS 2022 with Desktop development with C++ on Windows or a CUDA-compatible GCC on Linux.

```bash
python -m pip install -r local/terminal/requirements.txt
python scripts/qwen_exo/build_local.py
```

**Mac source build**: install Python 3.11+, CMake 3.24+, Ninja, the Xcode command line tools and [metal-cpp](https://developer.apple.com/metal/cpp/). Use the directory containing `Metal/Metal.hpp`.

```bash
python3 -m pip install -r local/terminal/requirements.txt
python3 scripts/qwen_exo/build_local.py --metal-cpp /path/to/metal-cpp
```

### 4. Enable MTP and start

Run the `--prepare-only` command once to download and verify the MTP weights. Then run the launch command. For subsequent starts, skip preparation. Set `STRATA_SOURCE=modelscope` before preparation to download from ModelScope. MTP proposes tokens and the target with LoRA verifies them. Use `--drafting off` to disable it.

**Windows PowerShell** (settings tested on RTX 4080 + Ryzen 7 5800X):

```powershell
$localArgs = @(
  "--model-path", "D:/models/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
  "--lora", "D:/models/DuckGPT-9218-FP32.qxl",
  "--model-name", "cyberduck-mini", "--context-length", "262144",
  "--drafting", "mtp", "--kv-resident", "8192",
  "--pool-workers", "7", "--pcie-frac", "0.55", "--lora-cache-mib", "128"
)
python scripts/qwen_exo/launch_local.py @localArgs --prepare-only
python scripts/qwen_exo/launch_local.py @localArgs
```

**Linux / Mac** (Bash or Zsh):

```bash
local_args=(
  --model-path "$HOME/models/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
  --lora "$HOME/models/DuckGPT-9218-FP32.qxl"
  --model-name cyberduck-mini --context-length 262144 --drafting mtp
)
python3 scripts/qwen_exo/launch_local.py "${local_args[@]}" --prepare-only
python3 scripts/qwen_exo/launch_local.py "${local_args[@]}"
```

For long prompts on CUDA, add `--prefill auto:16384` to the launch command. The engine can process up to 16,384 prompt tokens per chunk and automatically choose a smaller chunk to fit VRAM. Check `engine.prefill_cap` at `/metrics` after startup. This leaves the context length unchanged. With a separate QXL adapter, the defaults remain `auto:8192` in normal mode and a fixed `1024` with `--low-resource`. An explicit `--prefill auto:8192` or `--prefill auto:16384` overrides either default.

On CUDA, `--kv-resident 8192` keeps the full KV cache in host RAM and 8,192 positions on the GPU. Metal manages unified memory. Omit CUDA's KV, CPU worker, PCIe and adapter-cache flags on Mac.

**CUDA expert caching** works with both the built-in and standalone PLE tables. In the PowerShell `$localArgs` array, replace `"--ram-budget-gib", "0"` with `"--ram-budget-gib", "auto"` or omit that pair. The launcher reserves room for the OS, runtime, adapter and KV cache before sizing the expert cache from available RAM. A positive integer caps the cache in GiB. Use `0` to stream GPU cache misses from SSD.

Use `--plan-only` to preview the mode. After preparing the pack, the launcher checks available RAM again and reports the final plan on stderr. On a 32 GB system with about 23 GiB available, FP32 LoRA and `--context-length 65536 --kv-resident 4096 --drafting off`, both PLE configurations received a 6 GiB cache (`cuda-tiered`). The planner can fall back to `cuda-ssd` if there is no room for a cache. Restart after a memory upgrade to recalculate the budget. With enough headroom and `--low-resource` disabled, automatic sizing can select `cuda-resident` to keep all experts in GPU and host memory.

For **low-resource mode**, add `--low-resource` to both preparation and launch. MTP preparation reads large tensors in 16 MiB ranges. Rerun the same command to resume after an interruption. By default a slow transfer can continue as long as data arrives. Five minutes without data still stops the download. Set `STRATA_MTP_MAX_MIN` to cap the estimated remaining minutes, or set it to `0` to disable both limits.

FP32 LoRA + MTP was tested on Windows 11 with an RTX 5080 Laptop GPU (16 GB), 32 GB RAM and an NVMe SSD. To reproduce that SSD configuration in the PowerShell example, change `--context-length` to `8192`, change `--kv-resident` to `4096` and add `"--low-resource", "--ram-budget-gib", "0"` to the array. Set the client context to 8,192 tokens total for input and output. Low-resource mode also accepts `auto` for a partial expert cache.

#### Optional: trained PLE with per-row FP8 scales

The default is the PLE in the second GGUF. For a separately trained table, keep both original GGUF shards and the selected `.qxl`. Allow another 52.48 GB for this directory:

```text
DuckGPT-9218-PLE-FP8/
  native-ple.portable.json
  table/
    shard_0.safetensors
    ...
    shard_127.safetensors
```

Extend the argument array above before running the preparation and launch commands:

- PowerShell: `$localArgs += @("--ple-dir", "D:/models/DuckGPT-9218-PLE-FP8")`
- Bash / Zsh: `local_args+=(--ple-dir "$HOME/models/DuckGPT-9218-PLE-FP8")`

`--plan-only` checks the manifest and tensor headers. Preparation and startup verify every SHA-256 and row scale and reject invalid packages. The original `native-ple.json` is also accepted; shards always come from the local `table/` directory. The engine maps the shards on demand without creating a converted copy. Look for `fp8_e4m3_rowscale` in `ple.source`. Omit `--ple-dir` to revert to the GGUF. MTP and LoRA are independent of this option.

### 5. Connect clients

Open [Chat](http://127.0.0.1:30000/) or [Monitor](http://127.0.0.1:30000/#monitor). Configure Pi or OMP with `openai-responses`, base URL `http://127.0.0.1:30000/v1`, model `cyberduck-mini`, context `262144` and a suggested output limit of `32768`. Reasoning levels: `none`, `low`, `medium`, `xhigh`.

```bash
curl http://127.0.0.1:30000/v1/responses -H 'Content-Type: application/json' \
  -d '{"model":"cyberduck-mini","input":"What is 137 + 205?","reasoning":{"effort":"xhigh"},"max_output_tokens":256}'
```

Check `engine.drafting` in `/metrics` for `mtp`. After generation, look at `drafts_offered` and `drafts_accepted`. Short responses may have no proposals. If the proposer leaves too little room for experts, compare the same task with `--drafting off`.

[Server reference](docs/reference.en.md) · [Training guide](docs/native_dgx_grpo_rollouts.md) · [License](LICENSE) · [Third-party notices](NOTICE)
