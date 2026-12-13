<div align="center">
  <img src="assets/logo.png" alt="QWEN-EXO" width="76">
  <h1>QWEN-EXO booster</h1>
  <p>面向长任务 Agent 的 Qwen 推理、服务端记忆与训练工具。</p>
  <p><strong>简体中文</strong> · <a href="README_EN.md">English</a></p>
  <img src="banner.png" alt="QWEN-EXO booster" width="640">
</div>

基于 SGLang，提供 OpenAI 兼容 API、文件知识库、反思／工作记忆和可观测控制台。支持 Linux CUDA 与 Apple Silicon MLX；Windows 使用 WSL。不同模型、量化与硬件的支持范围需要分别确认。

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
