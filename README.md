<div align="center">
  <img src="assets/logo.png" alt="QWEN-EXO" width="76">
  <h1>QWEN-EXO booster</h1>
  <p>面向长任务 Agent 的 Qwen 推理、服务端记忆与训练工具。</p>
  <p><strong>简体中文</strong> · <a href="README_EN.md">English</a></p>
  <img src="banner.png" alt="QWEN-EXO booster" width="640">
</div>

基于 SGLang，提供 OpenAI 兼容 API、文件知识库、反思／工作记忆和可观测控制台。通用服务支持 Linux CUDA 与 Apple Silicon MLX，Windows 使用 WSL。另有独立的[本机 IQ3_S 入口](#本机-iq3_s)，可直接使用 Windows。

[快速开始](#快速开始) · [控制台与API](#控制台与api) · [训练](#训练) · [文档](#文档)

## 主要功能

- **按需读取知识**：文件保留在服务端，BM25提供短片段提示，模型通过`qwen_exo_memory_search`／`read`主动检索正文，不默认把整篇命中文档塞入每轮上下文。
- **反思与工作记忆**：从真实轨迹提取带证据的经验；模型可维护工作笔记，整理重复与过期内容。外部记忆不等于模型权重学习。
- **权限隔离**：支持共享、私有、仅私有和显式授权的超级读取模式。公网代理必须保留调用者真实API key。
- **Agent协议与观测**：区分reasoning、工具调用和最终回答；提供记忆调用记录、会话管理、注意力诊断和OpenAI兼容压缩接口。
- **推理与训练**：支持模型适配的MTP／DFLASH、原生LoRA及GPU优先Host KV；提供四台DGX的256K GRPO代码，训练默认不启动。

早期Q×K／Tensor Bank检索链路已下线。当前记忆检索以文件、词面搜索和模型按需读取为主。

<details>
<summary>控制台截图</summary>

![知识库](images/1.png)
![反思记忆](images/2.png)

</details>

## 快速开始

```bash
git clone https://github.com/huoji120/QWEN-EXO-booster.git
cd QWEN-EXO-booster
```

### 本机 IQ3_S

[独立入口](scripts/qwen_exo/launch_local.py) 仅面向 **x64 NVIDIA 独显 PC（Windows／Linux，SM75+）和 Apple Silicon Mac（原生 arm64，macOS 15+）**。使用本地 [Strata](https://github.com/Niko1221/Strata) 源码和对应的 `flash_next` CUDA／Metal 引擎（按 Strata 0.2.35 源码适配），不走 SGLang、MLX 或线上服务配置。此路径尚未用自有成品权重实测。

使用安装了 Strata `terminal/requirements.txt` 的 Python 环境。可选**原版 Strata + 已合并的 IQ3_S**，或**专用引擎 + 未合并的 IQ3_S + 独立 `.qxl`**。保留 GGUF 内的 tokenizer 和聊天模板。接受与 Strata `qwen/IQ3_S` 一致的混合专家布局，或所有路由 gate/up 为 IQ3_S、down 为 IQ4_NL 或 Q8_0 的自有布局。推荐第一分片放完整主干、第二分片只放 PLE；原 FP8 表须按 Strata 的 I8＋`strata.ple.scale` 格式封装。不会下载或重新量化底座。

```powershell
python scripts/qwen_exo/launch_local.py --low-resource --strata-root F:\project\Strata --model-path D:\models\duckgpt-IQ3_S-00001-of-00002.gguf --engine-path F:\project\Strata\build\Release\strata.exe
```

```bash
# Linux x64 / NVIDIA
python3 scripts/qwen_exo/launch_local.py --low-resource --strata-root ../Strata --model-path ~/Models/duckgpt-IQ3_S-00001-of-00002.gguf --engine-path ../Strata/build/strata --context-length 65536 --kv-offload on --kv-resident 8192

# macOS / Apple Silicon
python3 scripts/qwen_exo/launch_local.py --low-resource --strata-root ../Strata --model-path ~/Models/duckgpt-IQ3_S-00001-of-00002.gguf --engine-path ../Strata/engine/build-metal/strata
```

Windows 原生和 Linux x64 都使用 `--kv-offload auto|on|off`。`auto` 在上下文超过显存窗口时启用；`--low-resource` 默认窗口 4096，`--kv-resident 8192` 可指定窗口并强制卸载（至少 4096、4 的倍数且小于上下文）。完整 INT8 KV 放在锁页主机内存，显卡只保留窗口；索引和 GDN 状态仍占显存。启动前先按整个上下文预留 KV，再分配专家池；例如 128K／256K 分别预留约 1.75／3.5 GiB。主机空间不足会拒绝启动，不自动缩短上下文。实际以 `/metrics` 的 `engine.kv_resident` 为准。WSL 不启用此卸载路径，Mac 使用统一内存。`--ram-budget-gib 0` 只取消主机专家池，不取消 KV 预留。

- 先用 `--plan-only` 只读查看包布局和内存计划，或 `--prepare-only` 只制作缓存；这两种模式可省略 `--engine-path`，不启动服务。正式启动需保留引擎的组件清单、`BUILD.json` 或 CMake 构建目录。CUDA 使用第一张可见卡，可通过 `CUDA_VISIBLE_DEVICES` 选择。
- `--low-resource` 默认 8192 总上下文，减少预填充和空闲会话缓存。`--context-length` 可显式指定，最高为模型声明与 262144 中较小值，实际容量取决于设备。CUDA 自动分配显存热专家，`--ram-budget-gib` 限制主机专家池（0 为 GPU＋SSD，不代表进程零内存）；Metal 自动控制统一内存，低资源模式强制流式读取。
- `--cache-dir` 指向仓库外的本机 SSD。默认原位读取专家；`--contiguous-experts` 可用约一套专家大小的额外磁盘空间减少随机读。Metal 主干跨分片时还需要重排主干的磁盘空间。可用 `--expert-profile` 指定完整 48×512 的 Strata STRP 或 Basalt v1 热度表，不能传 `.basalt` 权重。
- 单会话文本服务，仅监听 `127.0.0.1:30000`（`--port` 可改），模型名 `duckgpt`，使用 Strata 的 `/v1/chat/completions`、`/v1/responses` 接口。可通过 `STRATA_API_KEY` 设置本机密钥。无在线记忆、RK Loop、MTP 或 QWEN-EXO 专属思考策略。

#### 独立挂载 LoRA（实验性）

只分发 `.qxl` 和配套引擎。使用者另备发布者指定的、**未合并**的 Flash-Next IQ3_S GGUF 全部分片。原版 Strata 的 `--loop-adapter` 不支持这种路由专家 LoRA。使用包含 `1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2` 的 Strata Git 仓库准备专用源码，不修改原仓库。需要 CMake 3.24+ 和 C++20 工具链，Windows 建议 VS 2022 与 CUDA 12.8。以下命令在 QWEN-EXO 根目录执行：

```bash
# Windows / Linux NVIDIA
python scripts/qwen_exo/prepare_local_engine.py --strata-root ../Strata --output ../Strata-QEXO --backend cuda
cmake -S ../Strata-QEXO/engine -B ../Strata-QEXO/build -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native -DSTRATA_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build ../Strata-QEXO/build --config Release --target strata

# Mac 改用下列命令，METAL_CPP 指向 metal-cpp 头文件目录
python3 scripts/qwen_exo/prepare_local_engine.py --strata-root ../Strata --output ../Strata-QEXO --backend metal
cmake -S ../Strata-QEXO/engine/metal -B ../Strata-QEXO/build -DMETAL_CPP_DIR="$METAL_CPP" -DCMAKE_BUILD_TYPE=Release
cmake --build ../Strata-QEXO/build --target strata
```

发布者：先从可信来源取得每个 GGUF 的 SHA-256，或用第一条命令计算。在能读取原生 v7 推理目录的机器上执行第二条，按分片顺序重复 `--base-sha256`。发布包只含摘要和第 16–47 层的共享 rank32、QSA/GDN rank16、路由 rank8（两个 rank4 块）投影，不含底座、训练状态或本机路径。默认 FP32；`--routed-dtype bf16` 仅缩小路由投影，存储舍入会改变结果。

```bash
python scripts/qwen_exo/launch_local.py --model-path "$GGUF" --plan-only --hash-base
python scripts/qwen_exo/export_local_lora.py --profile "$PROFILE" --adapter-sha256 "$ADAPTER_SHA256" --base-sha256 "$SHARD1_SHA256" --base-sha256 "$SHARD2_SHA256" --output /mnt/export/duckgpt.qxl
```

使用者：`ENGINE` 指向上面构建的 `build/strata` 或 Windows `build/Release/strata.exe`。Mac 保留专用源码目录中的着色器。每次启动校验包和所有底座分片（含 PLE），大文件读取会增加冷启动耗时。`--plan-only` 仅检查包头，不代表校验完成。更换 adapter 需重启本机进程。

```bash
python scripts/qwen_exo/launch_local.py --strata-root ../Strata-QEXO --model-path "$GGUF" --engine-path "$ENGINE" --lora "$ADAPTER_QXL" --low-resource
```

单卡、单会话、纯文本；不支持旋转底座。CUDA 路由投影使用锁页内存，CPU 和 GPU 共用；Metal 使用统一内存。路由 FP32 约 4.69 GiB，BF16 约 2.34 GiB，另加稠密投影和运行时开销。提示词与生成共用验证窗口，比批量预填充慢。哈希只能确认文件身份，不能保证 NVFP4 上训练的 LoRA 在 IQ3_S 底座上效果不变。

#### 离线合并原生 Flash-Next LoRA

在能读取完整绑定路径的服务器上，使用现有 QWEN-EXO Python 环境。`--profile` 指向包含 `qwen_exo_native_mid_lora` 的推理目录，非训练分片目录。第一条只估算容量；第二条才写入新盘上的独立 BF16 模型，`ADAPTER_SHA256` 取自已核对的适配器回执。

```bash
python scripts/qwen_exo/merge_flash_next_lora.py --profile "$PROFILE"
python scripts/qwen_exo/merge_flash_next_lora.py --profile "$PROFILE" --adapter-sha256 "$ADAPTER_SHA256" --output /mnt/export/flash-next-merged --write
```

v7 导出在 CPU 上逐投影解码，按独立 rank 块用 FP32 合并，保留视觉和 MTP，按当前 profile 的逐行或全局尺度恢复 PLE；不会改源文件或附加运行时 LoRA。默认使用底座原生 RoPE；`--rope profile` 才保留推理目录的 YaRN。`--shard-mib` 默认为 2048，单个大张量不会拆开。输出回执记录目标覆盖、BF16 舍入后有变化的元素数及各分片 SHA-256。此输出是后续 IQ3_S 校准和量化的输入，**不能直接传给本机 GGUF 启动器**。不保证与运行时 LoRA 逐位等价。

### Linux / CUDA

先准备兼容的本地模型、驱动和CUDA环境。构建脚本同时执行GPU预检，不是CPU-only操作：

```bash
bash scripts/qwen_exo/build_image.sh
```

部署入口：

- [Docker启动](scripts/qwen_exo/launch_js4090.sh)
- [已有Python环境的原生启动](scripts/qwen_exo/launch_native_js4090.sh)
- [模型与Flash-Next详细配置](docs/reference.zh-CN.md#qwen38-flash-next-nvfp4隔离单卡路径)

这两个启动入口的默认参数面向单张RTX PRO 6000 Blackwell参考配置，**不是所有Qwen模型或GPU的通用默认值**。已有托管设置可覆盖脚本默认值；模型路径、PLE、量化、上下文和显存预算应一起核对。`docker/compose.yaml`是上游SGLang示例，不是可直接使用的QWEN-EXO部署配置。

### Apple Silicon / MLX

```bash
bash scripts/qwen_exo/install_mlx.sh
export QWEN_EXO_MODEL_PATH=/path/to/compatible-qwen-model
export QWEN_EXO_DATA_PATH=/path/to/qwen-exo-runtime
bash scripts/qwen_exo/launch_mlx.sh
```

CUDA与MLX的模型、缓存和加速选项并不相同，不要直接复制另一平台的参数。

## 控制台与API

控制台默认仅供本地管理，访问`http://127.0.0.1:30000/qwen-exo/`。远程使用SSH隧道，不直接暴露管理接口：

```bash
ssh -N -L 30000:127.0.0.1:30000 <user>@<gpu-host>
```

主要页面：对话、知识库、反思记忆、请求轨迹、注意力诊断、服务器会话、模型目录、API密钥和设置。

OpenAI兼容请求示例；先将`QWEN_EXO_API_KEY`设置为控制台签发的密钥，模型名称以服务端列表为准：

```bash
curl --no-buffer http://127.0.0.1:30000/v1/responses \
  -H "Authorization: Bearer ${QWEN_EXO_API_KEY}" \
  -H 'Content-Type: application/json' \
  -d '{"model":"duckgpt","input":"你好","stream":true,"max_output_tokens":256}'
```

## 常用运行控制

| 设置 | 作用 |
|---|---|
| `QWEN_EXO_MEMORY_ENABLED=0` | 重启后关闭服务端记忆功能；不关闭普通历史与固定LoRA |
| `QWEN_EXO_SM120_MTP_ENABLED=0/1` | 已标记SM120模型的MTP开关；切换需重启 |
| `QWEN_EXO_KV_CACHE_DTYPE` | KV精度，独立于模型权重量化；原生Qwen4 Host KV支持FP8／NVFP4 |
| `SGLANG_QWEN4_GPU_KV_TOKENS=0` | 启动时按显存预算自动计算GPU／Host KV分层；正数会覆盖自动分配 |

自动分配会保留运行余量，不是把全部空闲显存填满；已有Host行不会在运行中自动迁回GPU。实际容量以本次启动日志为准。

## 训练

四台DGX Spark、每台一张GPU，使用**Ulysses CP4＋ZeRO-1**；默认每题4条轨迹，完整轨迹最多**262,144 tokens**（含输入、输出和工具结果）。

| 入口 | 默认行为 |
|---|---|
| `scripts/qwen_exo/prepare_dgx_grpo.py` | CPU校验并准备轨迹批次 |
| `scripts/qwen_exo/train_dgx_grpo.py` | CPU校验，不训练 |
| `scripts/qwen_exo/launch_dgx_grpo.py` | 仅打印四机计划，不连接服务器 |

支持完整v6/v7 Attention/GDN＋Shared/Routed LoRA。需要真实采样token IDs、旧log-prob、独立奖励及固定参考adapter；执行训练需显式授权。**CPU验证不代表四机256K显存容量、概率一致性或任务收益已经验收。** 详见[四机GRPO契约与命令](docs/native_dgx_grpo_rollouts.md)。

## 文档

- [四机GRPO：数据格式、启动、检查点和验收边界](docs/native_dgx_grpo_rollouts.md)
- [详细配置与历史验收存档（中文）](docs/reference.zh-CN.md)
- [Detailed reference and historical records（English）](docs/reference.en.md)
- [运行时源码](python/qwen_exo_booster/) · [启动与验证脚本](scripts/qwen_exo/) · [控制台源码](frontend/qwen-exo/)

旧README的长参数说明和实验记录保留在存档，历史性能数字不代表当前版本的保证。记忆命中、注意力权重和单次成功也不能单独证明模型能力提升。

## 开发与许可

CPU侧功能检查可从`test/registered/qwen_exo/`按模块运行；GRPO相关检查应隐藏GPU。控制台构建：

```bash
cd frontend/qwen-exo
npm ci
npm run build
```

Apache-2.0，基于[SGLang](https://github.com/sgl-project/sglang)二次开发。
