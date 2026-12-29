---
name: gb10-inference
description: Tune or troubleshoot QWEN-EXO Server on DGX Spark GB10 (SM121), including the optional two-node G128 INT8 CUDA Graph head, EAGLE, PLE and 500K context.
---

# DGX Spark：单路推理调优与双机输出头验收

适用于 QWEN-EXO **Server**，Linux aarch64、CUDA 13、GB10/SM121。单请求先做单机基线；若目标是多请求总吞吐，优先比较[独立副本池](../../../scripts/qwen_exo/serve_dgx_replica_pool.py)。这不是 Local 版或多机训练操作说明。

## 先确定现场

1. 区分诊断、测试和上线。诊断只看容器挂载、启动时间、实际参数、负载和数值日志；不读用户请求、输出、私有凭据。未获授权不发生成请求、不重启。切换前保存启动器、模型配置指纹、托管修订号和回滚入口，确认运行、排队、待处理 token 均为零。
2. 核对 `/qwen-exo/health` 的 `runtime_state=ready`、`/get_load`、`/get_server_info`（可能嵌套在 `server_args`）和本次启动日志。只提取需要的字段。旧日志、进程环境和模型目录名都不能单独证明实际分支。
3. 固定同一套主模型、原始 LoRA、PLE、tokenizer 和草稿映射。区分 ModelOpt 混合量化（NVFP4 路由专家、FP8 草稿 MoE）、G128 INT8 主模型白名单投影、INT8 草稿输出头和 FP8 KV。不要拿 `enable_lora` 判断原生 LoRA 是否装载。确认日志中实际安装、层范围和首个应用记录。

以下命令在仓库根目录执行。每台机器自行设置 `PROFILE` 为**相同内容**的已标记模型目录，`IMAGE` 为用本仓库构建的 aarch64 服务镜像。设置 `STATE` 为主机专用的持久化路径。模型和依赖路径必须以相同绝对路径挂载；不要复用其他数值配置的 runtime。`HEAD_DIR` 是每台机器各自独立的私有目录，不能放在模型目录内。

## 1. 建立可复现的单机基线

只有原始 ModelOpt profile 时，先以独立目录生成 INT8 profile；已有对应 profile 就跳过第一条。`SHORTLIST` 为来自同 tokenizer 的草稿映射，不能只替换配置哈希。`MAP` 指向新文件。没有匹配的词表时，先不启用 INT8 草稿头和 token map。

```bash
python3 scripts/qwen_exo/build_sm121_dense_profile.py --source "$BASE_PROFILE" --output "$PROFILE"
python3 scripts/qwen_exo/prepare_draft_vocab_map.py --model-path "$PROFILE" --rebind-map "$SHORTLIST" --output "$MAP"
```

```bash
export QWEN_EXO_IMAGE="$IMAGE" QWEN_EXO_MODEL_PATH="$PROFILE" QWEN_EXO_DATA_PATH="$STATE"
export QWEN_EXO_QWEN4_RK_LOOP=0 QWEN_EXO_SM121_DRAFT_INT8=1 QWEN_EXO_SPECULATIVE_TOKEN_MAP="$MAP"
export QWEN_EXO_SPECULATIVE_NUM_STEPS=3 QWEN_EXO_SPECULATIVE_EAGLE_TOPK=1 QWEN_EXO_SPECULATIVE_NUM_DRAFT_TOKENS=4
export QWEN_EXO_NATIVE_ROUTED_GROUPED_GEMM=1 QWEN_EXO_ROUTED_FINISH_FUSION=1
export QWEN_EXO_SM121_PERSISTENT_MOE=1 QWEN_EXO_SM121_JOINT_A_PREFILL=1
unset QWEN_EXO_GB10_GRAPH_HEAD_DIR
bash scripts/qwen_exo/launch_dgx_spark.sh
```

上面是前台命令。保持 classic p/q 拒绝采样、阈值 1、TP/PP/EP=1、完整 decode CUDA Graph、eager prefill。不要通过降低接受阈值、删除有限值断言或裁掉目标词表来换取速度。MTP 验证宽度为步数加一，受 QSA 环大小限制。比较 2/3 步时同步改为 3/4 行，二步只能在本地模式、无双机绑定时启动。

**500K 是可选参数，不是所有模型的默认能力。** 只有模型位置编码和实际分配容量已验证支持时，才在启动前使用以下设置。例如实机是扩展过的 512K profile：

```bash
export QWEN_EXO_CONTEXT_LENGTH=500000 QWEN_EXO_MAX_TOTAL_TOKENS=524416
export QWEN_EXO_MAX_RUNNING_REQUESTS=4 QWEN_EXO_CHUNKED_PREFILL_SIZE=1024
```

若已存在 `$STATE/service-config.json`，托管值会覆盖命令行。通过管理配置更新 `context_length`，保留其他字段；确认 `revision == applied_revision == healthy_revision` 和 `/get_server_info` 的实际值。KV 总池不等于单请求窗口。固定 EAGLE 3/1/4 预留 4 个 token；按渲染后长度计，499995 输入加 1 输出刚好到顶。长度校验不等于真实 500K 推理验收。

## 2. 两台机器准备可选的 CUDA Graph 输出头

主机保留完整模型和本地输出头。辅助机只计算 248320 词表的右半 124160 行。仅单请求、四行目标验证图分区；预填充、草稿和其他批量走本地。与 `QWEN_EXO_GB10_HEAD_TP_*` 的 eager NCCL 通道互斥。不要混用旧的 BF16 或逐层专家 peer、旧 `.so` 或旧控制文件。

在两端分别编译。需要 C++17、UCX 开发头文件和运行库，镜像内也要有 ABI 兼容的 `libucp.so.0`、`libucs.so.0` 和支持 `raw_cuda_graph_exec()` 的 PyTorch。仅在可信私网使用；SSH 转发的是会合连接，UCX 数据不经 SSH 加密。用 `ibdev2netdev` 或 `ibv_devinfo` 核对各自设备、端口与 GID，`RDMA_PORT` 如 `mlx5_0:1`，不要照搬别人的设备名。

```bash
umask 077
export HEAD_DIR="$HOME/.local/share/qwen-exo/gb10-head"
mkdir -p -m 700 "$HEAD_DIR"
export UCX_NET_DEVICES="$RDMA_PORT" UCX_TLS=rc,self UCX_RNDV_THRESH=1048576
g++ -O3 -std=c++17 -fPIC -pthread -shared -Wall -Wextra \
  scripts/qwen_exo/gb10_verify_{transport,ucx}.cc \
  -l:libucp.so.0 -l:libucs.so.0 -ldl -o "$HEAD_DIR/libgb10_graph_head.so.new"
mv "$HEAD_DIR/libgb10_graph_head.so.new" "$HEAD_DIR/libgb10_graph_head.so"
```

有自定义头文件路径时传入 `-I`。可先在带 PyTorch、pytest 和 UCX 的环境里执行 `GB10_TEST_LIBRARY_DIR="$HEAD_DIR" PYTHONPATH=python python3 -m pytest -q test/registered/qwen_exo/test_gb10_graph_head.py`，这验证 CPU 通道和失败处理，不替代 GPU 审计。

**辅助机**：确保 `$PROFILE` 包含 `config.json`、`model.safetensors.index.json` 和原始 BF16 输出头所在的 shard。使用单独服务终端运行：

```bash
verbs=(/sys/class/infiniband/"${UCX_NET_DEVICES%:*}"/device/infiniband_verbs/uverbs*)
[[ ${#verbs[@]} == 1 && -c /dev/infiniband/${verbs[0]##*/} ]] || exit 1
docker run --rm --name qwen-exo-head-peer --gpus all --network host --cap-drop ALL \
  --device "/dev/infiniband/${verbs[0]##*/}" --ulimit memlock=-1:-1 \
  --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp:rw,exec,size=3g \
  -v "$PWD:/engine:ro" -v "$PROFILE:/profile:ro" -v "$HEAD_DIR:/head" \
  -e HOME=/tmp -e PYTHONPATH=/engine/python -e PYTHONDONTWRITEBYTECODE=1 \
  -e UCX_NET_DEVICES -e UCX_TLS -e UCX_RNDV_THRESH -e UCX_IB_GID_INDEX \
  --entrypoint /usr/bin/python3 "$IMAGE" -B -m qwen_exo_booster.gb10_verify_peer \
  --model-path /profile --directory /head
```

**主机**：等辅助机 `GB10 G128 head peer ready` 后，使用已验证的 SSH 别名 `PEER` 和辅助机实际绝对路径 `PEER_HEAD_DIR` 建立转发（独立终端，保留连接）。路径应在私有目录内。不要删除仍在使用的 socket。

```bash
ssh -NT -o BatchMode=yes -o StrictHostKeyChecking=yes -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=15 -L "$HEAD_DIR/relay.sock:$PEER_HEAD_DIR/peer.sock" "$PEER"
```

保留第 1 节的环境，在主机设置 `QWEN_EXO_GB10_GRAPH_HEAD_DIR` 后重新启动。只有授权且服务排空后才替换旧进程。两端必须更新到同一版本；会合阶段校验协议、配置、右半 G128 权重和 BF16 scales。

```bash
export QWEN_EXO_GB10_GRAPH_HEAD_DIR="$HEAD_DIR"
select_head() { printf '%s\n' "$1" > "$HEAD_DIR/mode.new" && mv "$HEAD_DIR/mode.new" "$HEAD_DIR/mode"; }
select_head local
bash scripts/qwen_exo/launch_dgx_spark.sh
```

## 3. 验证后再提速

在主机另一个有相同 `HEAD_DIR` 和 `select_head` 定义的终端操作。只在请求间切换。文件缺失或 `local` 使用本地输出头。双机绑定在启动时就需要可用的辅助机，即使初始模式是 local。

1. 要求启动时出现 `GB10 G128 head verified`；两端无 CUDA/OOM、调度器错误。`select_head audit` 后发送一条无副作用、至少多轮解码的请求。审计图比较每个 BF16 输出位，同时仍返回本地结果。
2. `select_head local` 后再发送一次单路请求，触发日志汇总。必须看到 `GB10 head audit calls` 大于零、`mismatches=0`；若无记录，检查是否确实执行了四行目标验证图。失败时停止实验，不能把未验证的分区当作成功。
3. `select_head head` 后，在稳定、无并发的多个 128 轮窗口中检查 `Δpeer_calls / Δhead_replays` 约为 1，避开预热、审计和切换边界。该计数在提交前采集，异步完成可有一轮偏差。不要将启动标志当成分区证据。
4. 按 local/head/head/local 交替跑同输入、同映射、同采样和等输出长度；区分冷/热缓存的 TTFT、首字后的解码率、端到端耗时和 MTP 接受长度。固定 384 输出上限，每类输入至少三轮；报告中位数、输出哈希是否一致、终态和短题正确数。过滤空闲或插入预填充的调度窗口，`1000 × accept_len / gen_throughput` 仅估算毫秒/轮。
5. 回退：健康连接下先 `select_head local`。如发生通信错误或审计失败，不重放已提交的请求；排空并停止主服务，取消 `QWEN_EXO_GB10_GRAPH_HEAD_DIR`，用相同标记模型和 runtime 重启本地版，再关闭专属转发和辅助服务。切换到不同数值 profile 必须使用对应 runtime。

## 调优经验与适用范围

- 实机定制版的旧 `head-only` 在 INT8 路径会变成逐层专家协作：RK 关闭时每轮 32 次交换，K2 时 36 次。分区输出头只要一次。一次专家 2+2 拆分实验在预热中触发 `invalid routed weight`，没有采纳；不要删断言。
- 双 GB10 上，旧配置和无 RK 的输出头分区配置各用两种输入、三轮、384 tokens，合并解码率中位数 26.89 → 32.91 t/s。定制版审计 21 次输出头、672 次专家比较无差异。不同轮输出哈希和 MTP 接受率会变化；该数字不是主线版的保证，也不能归因于某一个开关。
- Triton 3.6.0 的 GB10 FP8 草稿 MoE 使用 E=512、N=640、128×128 block 的两份配置。单行和双行使用专门 tile，三行及以上沿用基准。检查两条 `Using MoE kernel config` 日志。它不替换主模型的 NVFP4 Marlin。升级 Triton 后应重新比较门控、激活、下投影与合并全流程及换输入图回放，不要直接改目录名。
- 分组 GEMM 主要优化大块预填充。PLE 1 MiB 原始行缓存只在重复访问时有稳定优势，高未命中时可能回退。保留 mmap 基线，独立测量后再开。更多背景见[中文参考](../../../docs/reference.zh-CN.md)和 [English reference](../../../docs/reference.en.md)。
