# 四台 DGX 的原生 Agent GRPO

本入口消费外部已经采集、评分的 Agent 轨迹。它不采样、不执行任务、不调用 verifier/Judge、不重启服务，也不自动部署模型。`prepare_dgx_grpo.py` 只准备数据，`train_dgx_grpo.py` 默认仅 CPU 校验，`launch_dgx_grpo.py` 默认仅输出本地启动计划。

## 执行与容量契约

- 四台 Linux DGX Spark，每台一个 GPU、一个 rank；复用 Ulysses CP4 上下文并行和按参数名分配的 ZeRO-1 Adam 所有权。不是四条独立的 64K 样本，也不是截断梯度。
- 最大 **262,144 个原生 token**，包括系统提示、工具定义、用户输入、所有生成内容、环境观察和最终工具结果。每轮 `input_ids + output_ids` 及整条 `final_input_ids` 均受限；不允许输入已达 256K 后再无限追加输出。
- 默认每题 **4 条**独立轨迹，可用 `--group-size` 改为至少 2；任务数默认 3，可用 `--expected-tasks 1` 做单题准备。所有任务须具有相同组大小。
- 训练按当前完整 native Attention/GDN＋shared/routed LoRA 元数据加载，支持现有 v6/v7 adapter，不再强制旧版 16–31 层 shared-down v2。四机上下文执行需要每个 shard 至少 9 tokens，因此每轮训练序列至少 36 tokens。
- 本次交付为代码准备。CPU 边界检查不证明四机 NCCL、256K GPU 容量、真实采样概率一致性或任务收益；这些必须在另行授权后验证。

## 输入数据

原始轨迹、分数和训练产物必须放在源码树外，不提交 GitHub。JSONL 使用物理 LF 行边界，拒绝空行、重复键和非有限数字。旧版单机 schema 不作为兼容别名接收；迁移须保留原始 token 和概率，重新计算来源绑定，不能把旧格式重新命名当成重新采样。

### `rollouts.jsonl`

每行一条 `native-dgx-grpo-rollout-v1`，字段严格：

| 字段 | 内容 |
|---|---|
| `task_id`, `rollout_id` | 非空任务 ID；rollout ID 全批唯一 |
| `actor` | `adapter_sha256`、`profile_config_sha256`、`tokenizer_sha256` |
| `sampling` | 下方完整且精确的采样设置 |
| `memory_enabled` | 必须为 `false`，并有实际采集配置证据 |
| `stop_reason` | `verified_success`、`agent_finished` 或 `budget` |
| `steps` | 非空步骤数组 |
| `final_input_ids` | 最后动作和工具全部结算后的完整上下文 |

```json
{"temperature":1.0,"top_p":1.0,"top_k":-1,"repetition_penalty":1.0,"frequency_penalty":0.0,"presence_penalty":0.0,"think_shaping":false}
```

每个步骤恰好包含：`input_ids`、`output_ids`、`old_logprobs`、`finish_reason`、`action_complete`、`tools_settled`。token ID 为非负整数；旧概率为逐输出 token 的有限、非正自然对数。`finish_reason` 必须为 `stop`，两个结算标志必须为 `true`。

同任务第一轮输入完全相同，环境也应从相同快照独立重置。同一批 actor 和采样设置一致。后续输入必须以此前 `input_ids + output_ids` 为精确前缀；不能事后改写 Think、重新分词、裁剪、摘要或拼接未来信息。最后工具结果必须完整进入 `final_input_ids`，不要求捏造最终助手总结。超限、半个工具调用或未结算观察应拒收，不静默修剪。

只接收实际采样时记录的旧策略概率，不能补零、换模型评分或用更新后的模型回填。保留真实推理 profile、量化、模板、tokenizer、所有采样处理器和记忆开关的独立审计材料。哈希和布尔声明不能替代真实配置证据。

`profile_config_sha256` 绑定训练原始底模 `PROFILE/config.json`，不是任意 serving adapter profile。`tokenizer_sha256` 为 `tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja` 三文件 SHA 映射的规范 JSON SHA；可调用 `native_dgx_grpo_training.tokenizer_sha256(PROFILE)`。

### `scores.jsonl`

每行一条 `native-dgx-grpo-score-v1`：`task_id`、`rollout_id`、`rollout_sha256`、`reward`、`evidence`、`judge_id`、`verifier`。必须恰好覆盖全部轨迹。

- `reward` 为 `[-1,1]` 的有限数值；每条完整轨迹一个终局评分，不能按工具轮重复添加。
- `evidence` 为非空证据引用列表，`judge_id` 为验证器或评审规则版本标识。不要求必须调用 LLM Judge，可直接使用外部 verifier 的真实结果。
- `verifier` 恰好含 `status`（`pass/fail/unknown`）和 `artifact_sha256`。`pass/fail` 必须绑定真实产物摘要；`verified_success` 必须对应 `pass`。基础设施故障和证据缺失不得伪装为策略失败。
- `budget` 不自动决定奖励；只能依据实际任务规则和证据评分。准备器不编造分数、不强行拉开同分结果。

规范记录哈希使用 `native_dgx_grpo_data.canonical_sha256`；它采用排序键、UTF-8、无额外空白的规范 JSON。文件字节摘要与记录摘要不同。数据、奖励、输出长度或来源变化都需要重新绑定。

## 优势与损失

组内总体标准差：`A_i=(r_i-mean(r))/(std_population(r)+1e-8)`。同分组保留且优势精确为零；全部组同分时拒绝训练更新，不伪造对比信号。

只对每轮实际生成 token 计算损失，包括 Think、工具调用和生成的结束标记；系统、用户、工具观察及最终结算上下文不作为策略目标。每个动作 token 权重为 `1/(任务数 × 组大小 × 本轨迹动作token数)`，整批累积后只做一次 optimizer update。参考策略使用相同权重的 k3 sampled KL，默认 `beta=0.02`、`clip_epsilon=0.2`，不声称它是旧策略采样下的精确全分布 KL。

四个 rank 按全局因果位置分配动作预测：shard 末尾 hidden 可预测下个 shard 首 token；没有本地动作标签的 rank 仍参与 backward 和所有集体通信。Routed 梯度活跃集合须跨整个批次累积，再进行所有权归约与更新。

## 准备与默认校验

以下均不启动训练；路径需替换为实际存在的私有文件。

```bash
PYTHONPATH=python python scripts/qwen_exo/prepare_dgx_grpo.py \
  --rollouts /private/grpo/rollouts.jsonl --scores /private/grpo/scores.jsonl \
  --output /private/grpo/batch.json --expected-tasks 1 \
  --group-size 4 --max-tokens 262144

PYTHONPATH=python python scripts/qwen_exo/train_dgx_grpo.py \
  --batch /private/grpo/batch.json --profile /models/base-profile \
  --initial-adapter /private/grpo/actor.safetensors \
  --reference-adapter /private/grpo/reference.safetensors \
  --max-context-tokens 262144
```

Actor/reference 要使用相同 adapter 几何和底模身份。参考 adapter 在RL阶段保持固定。训练开始前会重放所有旧策略概率，最大绝对误差超过 `1e-4` 就拒绝；实际 serving 与训练执行路径可能不一致，不能靠篡改旧概率绕过门禁。

## 四机启动计划

```bash
python scripts/qwen_exo/launch_dgx_grpo.py \
  --hosts spark-1 spark-2 spark-3 spark-4 \
  --python /existing/venv/bin/python --source-directory /existing/source \
  --output-root /existing/private-runs --run-id grpo-batch-001 \
  --master-addr 192.168.200.11 --master-port 29651 \
  -- \
  --batch /private/grpo/batch.json --profile /models/base-profile \
  --initial-adapter /private/grpo/actor.safetensors \
  --reference-adapter /private/grpo/reference.safetensors \
  --weight-manifest /private/grpo/base-weights.json \
  --weight-manifest-sha256 ACTUAL_MANIFEST_SHA256 \
  --max-context-tokens 262144
```

默认只打印计划，不SSH、不创建远程目录。所有节点必须事先准备相同源码、Python环境、逻辑输入路径和哈希绑定资产。输出为每台 `<output-root>/<run-id>/checkpoint`；run ID和输出必须全新，不覆盖其他任务。

未来明确授权执行时，必须在 `--` 之前同时增加 `--execute --authorize-gpu --authorize-training`。每台经 `torch.distributed.run` 启动一个GPU rank；控制器拥有输出、rank和训练模式参数，不能通过透传参数覆盖。运行者应先确认四张GPU不承载现有训练或推理；启动器不会停止现有服务来腾出资源。控制器使用独立run身份和租约，失败清理仅限身份匹配的本次进程。

## 检查点与后续批次

首次GRPO使用独立Adam，不继承SFT的优化器状态。后续使用 `--resume-directory` 接收已提交的DGX GRPO检查点，恢复四owner的Adam/RNG、参数年龄和批次消费记录。SFT companion或未完成的rank文件不是RL恢复点；不会将GRPO伪装成SFT checkpoint。

更新产物只有四rank校验和完成提交后才可恢复。下一批必须来自当前actor，继续通过旧概率门禁；已消费批次不能再次充当新采样。此入口不自动采集下一批、不执行verifier、不替换在线adapter。

## 验收边界

本地CPU验证覆盖结构、哈希、完整256K数据边界、跨shard动作索引及损失梯度、检查点与默认不执行边界。已实际运行准备CLI，保留一题四条各262144-token的合成结算上下文；无授权训练命令被拒绝，四机启动命令默认只生成rank0–3计划，未访问远端。该CLI样例只证明结构和执行边界，不是真实采样数据。它不等于四台DGX上已训练成功。首次实训前仍需另行授权验证真实采样概率、完整模型CP4 forward/backward和256K容量；遇到不一致应保留证据并拒绝更新，不缩短输入或绕过检查。
