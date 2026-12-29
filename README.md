<div align="center">
  <img src="assets/logo.png" alt="QWEN-EXO" width="76">
  <h1>QWEN-EXO booster</h1>
  <p><strong>简体中文</strong> · <a href="README_EN.md">English</a></p>
  <img src="banner.png" alt="QWEN-EXO booster" width="640">
</div>

| 版本 | 适合谁 | 启动后打开 |
| --- | --- | --- |
| [QWEN-EXO 服务器版](#server) | 团队部署、知识库、长期记忆、API 密钥管理与训练 | [管理控制台](http://127.0.0.1:30000/qwen-exo/) |
| [Local 个人版 · cyberduck-mini](#local) | 在个人电脑上运行 IQ3_S + LoRA，接入 Pi、OMP 或自己的应用 | [聊天](http://127.0.0.1:30000/) · [监控](http://127.0.0.1:30000/#monitor) |

两个版本独立运行，都提供 OpenAI 兼容接口。默认端口都是 `30000`，同机同时启动时给 Local 加 `--port 30001`，客户端也改用该端口。

```bash
git clone https://github.com/huoji120/QWEN-EXO-booster.git
cd QWEN-EXO-booster
```

<a id="server"></a>
## QWEN-EXO 服务器版

服务器版提供文件知识库、按需检索、工作与反思记忆、共享及私有权限、请求轨迹和注意力诊断。控制台可以管理模型、会话、API 密钥和推理设置。

**服务器版底座**：[NVIDIA Qwen3.8-Flash-Next NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4)。服务器版使用原生 LoRA；下方个人版的 `.qxl` 只适用于指定的 IQ3_S 底座。

**Linux / CUDA**：准备好兼容的本地检查点、GPU 驱动和 Docker，把下面两个目录改成实际路径。参考脚本面向单卡 RTX PRO 6000 Blackwell；其他配置先看[部署说明](docs/reference.zh-CN.md#快速开始)。

```bash
export QWEN_EXO_MODEL_PATH=/srv/models/qwen
export QWEN_EXO_DATA_PATH=/srv/qwen-exo
bash scripts/qwen_exo/build_image.sh
bash scripts/qwen_exo/launch_js4090.sh
```

- 已有 Python 环境可用[原生启动脚本](scripts/qwen_exo/launch_native_js4090.sh)。服务器版 Apple Silicon 走 [MLX 安装](scripts/qwen_exo/install_mlx.sh)和 [MLX 启动](scripts/qwen_exo/launch_mlx.sh)。
- [管理控制台](docs/reference.zh-CN.md#控制台)默认监听回环地址。远程管理使用 SSH 隧道；客户端用控制台签发的密钥和 `/v1/models` 列出的模型名。
- DGX Spark（GB10 / SM121，aarch64）：`build_image.sh` 自动选择 aarch64 底座镜像；准备好带 `qwen_exo_native_mid_lora` 绑定的模型 profile 后，用 `scripts/qwen_exo/launch_dgx_spark.sh` 启动（默认启用 SM121 候选内核与实验性 RK Loop ×2），管理面仍只监听回环地址。
- [DGX Spark 推理调优 Skill](.claude/skills/gb10-inference/SKILL.md)：先测单机基线，再按需启用双机 INT8 输出头分区。包含 500K 上下文、MTP、FP8 草稿 MoE 调优，以及 CUDA Graph 逐位校验、测速和回退步骤。
- [四机 DGX Spark 训练](docs/native_dgx_grpo_rollouts.md)涵盖 256K GRPO 数据、启动和检查点。推理服务不会自动开始训练。

<a id="local"></a>
## Local 个人版 · cyberduck-mini

单机、单会话、纯文本，支持工具调用、Chat Completions 和 Responses。个人版使用仓库内的 [CUDA / Metal 引擎](local/)，不需要安装服务器版。聊天记录由客户端保存，不含服务器版知识库、跨会话记忆和管理控制台。

### 1. 选择配置

| 平台 | 建议配置 | 说明 |
| --- | --- | --- |
| Windows / Linux x64 | RTX 4080 16 GB、128 GB 内存、NVMe SSD | Windows 实测配置。支持 SM75+ 的 NVIDIA 独显，内存紧张时可用 `--low-resource`。 |
| Apple Silicon，macOS 15+ | **推荐 128 GB 统一内存**，高速内置 SSD | 64 GB 是建议尝试的下限；64 / 96 GB 预计需要从 SSD 分批读取专家。 |

**Mac 尚未实机测试，可能存在兼容性问题，遇到问题请自行排查和修改。** 以 262,144 上下文、完整 FP32 LoRA 和 MTP 估算，常驻工作集约 71 GiB。先用 `--plan-only` 查看本机规划。建议为模型、草稿和缓存预留至少 120 GB 可用磁盘空间；满血版建议预留 175 GB。

### 2. 下载 IQ3_S 底座和 cyberduck-mini 权重

从 [ModelScope 的 Qwen3.8-Flash-Next GSQ-RCO](https://www.modelscope.cn/models/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) 下载下面**两份未合并的 IQ3_S 分片**，保留原文件名，放到同一目录。示例用 Windows 的 `D:/models` 或 Linux、Mac 的 `~/models`。

| 文件 | 大小 |
| --- | ---: |
| [Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf](https://www.modelscope.cn/models/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/6ac9406afe74db316b11a3865a3382c7bedbcf34/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf) | 54.82 GB |
| [Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf](https://www.modelscope.cn/models/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/6ac9406afe74db316b11a3865a3382c7bedbcf34/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf) | 28.80 GB |

**LoRA 和训练版 PLE**：[从魔搭下载 cyberduck-mini-preview](https://www.modelscope.cn/models/huoji120/cyberduck-mini-preview)。使用 QWEN-EXO Local 推理时，以下两份 LoRA **只需选一份**，放在两份 GGUF 所在的目录。仓库为私有时，请使用有访问权限的账号登录。

| 方案 | 下载内容 | 额外大小 |
| --- | --- | ---: |
| 标准版（推荐） | `DuckGPT-9218-FP32.qxl` | 5.14 GB |
| 轻量版 | `DuckGPT-9218-BF16.qxl` | 2.63 GB |
| 满血版 | 标准版加 `DuckGPT-9218-PLE-FP8/`，启动时指定 `--ple-dir` | 57.62 GB |

也可以在 **GGUF 所在目录** 执行以下命令下载标准版。轻量版将下载和启动命令中的 `FP32` 改为 `BF16`。

```bash
python -m pip install -U modelscope
modelscope login
modelscope download huoji120/cyberduck-mini-preview --local-dir . --include "DuckGPT-9218-FP32.qxl"
```

满血版再下载可移植清单和全部 128 个分片（约 52.48 GB）：

```bash
modelscope download huoji120/cyberduck-mini-preview --local-dir . --include "DuckGPT-9218-PLE-FP8/native-ple.portable.json" "DuckGPT-9218-PLE-FP8/table/*.safetensors"
```

回到代码仓库根目录，继续编译和启动。

FP32 文件 SHA-256：`942a3f7d9a722777541e10e900b2843f3706f2ec19d9e713949c7016ba7c1ad0`。已有原生 v7 权重可用[导出工具](scripts/qwen_exo/export_local_lora.py)生成 `.qxl`。仅运行底座时删掉 `--lora` 和对应路径；只改模型名不会加载 LoRA。

### 3. 安装 Local 引擎

**Windows x64 免编译**：使用 64 位 Python 3.11+、支持 AVX2 的 CPU 和支持 CUDA 12.8 的 NVIDIA 驱动。在仓库根目录运行：

```powershell
python -m pip install -r local/terminal/requirements-win-cuda.txt
python scripts/qwen_exo/build_local.py --prebuilt
```

第一条命令安装 Python 依赖和 NVIDIA 运行库，第二条从 [GitHub Release](https://github.com/huoji120/QWEN-EXO-booster/releases/tag/local-win64-cu128-eec21bf3a5) 下载并校验引擎。无需安装 Visual Studio、CMake 或 CUDA Toolkit。也可以先下载 ZIP，再把本地 ZIP 路径传给 `--prebuilt`。不会覆盖已有的本机编译版本。

包内含 SM75、80、86、89、90、120 的原生内核。Windows 实测覆盖 RTX 4080（SM89）和低资源模式下的 RTX 5080 Laptop GPU（SM120）。若 RTX 50 系在长输入下出现问题，建议使用 CUDA 13+ 从源码编译。

**Windows / Linux 源码编译**：使用 Python 3.11+、CMake 3.24+、Ninja、CUDA 12.8+ 和 C++20 工具链。Windows 安装 VS 2022 的“使用 C++ 的桌面开发”，Linux 使用与 CUDA 匹配的 GCC。

```bash
python -m pip install -r local/terminal/requirements.txt
python scripts/qwen_exo/build_local.py
```

**Mac 源码编译**：安装 Python 3.11+、CMake 3.24+、Ninja、Xcode 命令行工具和 [metal-cpp](https://developer.apple.com/metal/cpp/)，把路径换成包含 `Metal/Metal.hpp` 的目录。

```bash
python3 -m pip install -r local/terminal/requirements.txt
python3 scripts/qwen_exo/build_local.py --metal-cpp /path/to/metal-cpp
```

### 4. 开 MTP 并启动

首次运行 `--prepare-only` 下载并校验 MTP 草稿权重，完成后运行下一条命令。以后只需启动。下载慢时，在准备前设置 `STRATA_SOURCE=modelscope`。MTP 提议后续 token，由挂载 LoRA 的目标模型验证。`--drafting off` 关闭加速。

**Windows PowerShell**（RTX 4080 + Ryzen 7 5800X 实测配置）：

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

**Linux / Mac**（Bash 或 Zsh）：

```bash
local_args=(
  --model-path "$HOME/models/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
  --lora "$HOME/models/DuckGPT-9218-FP32.qxl"
  --model-name cyberduck-mini --context-length 262144 --drafting mtp
)
python3 scripts/qwen_exo/launch_local.py "${local_args[@]}" --prepare-only
python3 scripts/qwen_exo/launch_local.py "${local_args[@]}"
```

在 CUDA 上处理长提示词时，可在启动命令中加 `--prefill auto:16384`。每批最多预填充 16,384 个 token，显存紧张时引擎会自动缩小分块。运行后可在 `/metrics` 的 `engine.prefill_cap` 查看实际值。这个设置不改变上下文长度。省略该参数时，独立 QXL 适配器沿用常规模式的 `auto:8192` 或 `--low-resource` 下的固定分块 `1024`。显式指定 `--prefill auto:8192` 或 `--prefill auto:16384` 会覆盖上述默认值。

CUDA 可用 `--kv-resident 8192` 将完整 KV 放在主机内存，显存保留 8,192 个位置。Mac 由 Metal 管理统一内存，不传 CUDA 的 KV、线程、PCIe 或热缓存参数。

**CUDA 专家缓存**适用于标准版和独立 PLE 版。在 PowerShell 的 `$localArgs` 中将 `"--ram-budget-gib", "0"` 改为 `"--ram-budget-gib", "auto"`，或直接省略这两个参数。启动器会根据当前可用内存为系统、运行时、适配器和 KV 留出空间，再分配专家缓存。正整数表示 GiB 上限，`0` 强制从 SSD 读取显存未命中的专家。

可以先用 `--plan-only` 查看预计模式。准备完成后，启动器再次检查可用内存，并在标准错误输出中报告最终计划。以 32 GB 内存、FP32 LoRA、`--context-length 65536 --kv-resident 4096 --drafting off` 为例，约 23 GiB 可用时，两版均分到 6 GiB 缓存（`cuda-tiered`）。缓存空间不足时可回退到 `cuda-ssd`。升级内存后重启即可重新计算，空间充足且未启用 `--low-resource` 时可选用 `cuda-resident`，让全部专家驻留在显存和内存中。

**低资源模式**下，在准备和启动时都加上 `--low-resource`。准备 MTP 时，下载器按 16 MiB 分块读取大张量，断线后用原命令续传。默认只要仍有数据到达，就不会因预计剩余时间过长而退出。连续 5 分钟无数据仍会停止。设置 `STRATA_MTP_MAX_MIN` 可指定预计剩余时间上限（分钟），设为 `0` 则关闭这两项限制。

Windows 11、RTX 5080 Laptop GPU 16 GB、32 GB 内存和 NVMe SSD 上实测了 FP32 LoRA + MTP。要复现当时的 SSD 配置，在上面的 PowerShell 示例中把 `--context-length` 改为 `8192`，把 `--kv-resident` 改为 `4096`，再往数组里加 `"--low-resource", "--ram-budget-gib", "0"`。客户端也设为 8,192 上下文，输入和输出共用此额度。低资源模式也可以使用 `auto` 分配部分专家缓存。

#### 可选：训练版 PLE（FP8 逐行缩放）

默认读取第二份 GGUF 内的 PLE。要使用独立训练表，仍保留两份原始 GGUF 和所选 `.qxl`，另准备约 52.48 GB 的分片。目录结构如下：

```text
DuckGPT-9218-PLE-FP8/
  native-ple.portable.json
  table/
    shard_0.safetensors
    ...
    shard_127.safetensors
```

在上面的参数数组里加一项，再运行准备和启动命令：

- PowerShell：`$localArgs += @("--ple-dir", "D:/models/DuckGPT-9218-PLE-FP8")`
- Bash / Zsh：`local_args+=(--ple-dir "$HOME/models/DuckGPT-9218-PLE-FP8")`

`--plan-only` 只检查清单和张量头。准备和启动时校验全部分片的 SHA-256 与逐行缩放，失败即停止。清单也可使用原始 `native-ple.json`，文件始终从本地 `table/` 读取。引擎按需映射原始分片，不生成转换副本。启动输出的 `ple.source` 应为 `fp8_e4m3_rowscale`。移除 `--ple-dir` 即可切回 GGUF。MTP 和 LoRA 开关独立于 PLE。

### 5. 连接客户端

打开[本地聊天](http://127.0.0.1:30000/)或[性能监控](http://127.0.0.1:30000/#monitor)。Pi / OMP 选择 `openai-responses`，地址 `http://127.0.0.1:30000/v1`，模型 `cyberduck-mini`，上下文 `262144`，建议单次输出上限 `32768`。思考档位：`none`、`low`、`medium`、`xhigh`。

```bash
curl http://127.0.0.1:30000/v1/responses -H 'Content-Type: application/json' \
  -d '{"model":"cyberduck-mini","input":"What is 137 + 205?","reasoning":{"effort":"xhigh"},"max_output_tokens":256}'
```

在 `/metrics` 确认 `engine.drafting` 为 `mtp`，生成后查看 `drafts_offered` 和 `drafts_accepted`。短回答可能没有草稿。若 MTP 占用显存后反而变慢，用相同任务对比 `--drafting off`。

[服务器版详细参考](docs/reference.zh-CN.md) · [训练指南](docs/native_dgx_grpo_rollouts.md) · [许可](LICENSE) · [第三方声明](NOTICE)
