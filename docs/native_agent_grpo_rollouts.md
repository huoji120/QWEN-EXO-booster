# 原生 Agent GRPO：采集与独立评分契约

本流程只接收用户另行采集并交付的轨迹，不运行任务、不采样、不调用 Judge 模型。准备命令只使用 CPU 和 Python 标准库，不调用模型、工具、远程服务器或 GPU，不启动训练。默认一次 **3 个任务，每个任务 10 条独立 rollout，每条完整轨迹最多 30,000 个原生 token**。这 30 条不是 30 个独立任务，不能据此宣称泛化提升；也支持先用一个任务试点。

## 为什么不能只有对话文本

GRPO 需要对每个实际生成 token 计算新策略与采样时旧策略的概率比。只有文字、ChatML、工具结果或人工评分不足以恢复这一分布。必须保留：

- 实际推理使用的 `input_ids`、实际采样得到的 `output_ids`，包括 Think、工具调用格式和生成的结束标记；不能事后重写 Think 或重新分词冒充原始 ID。
- 与每个输出 token 一一对应的 **自然对数** `old_logprobs`，来自采样时真实策略；不得填零、猜测、使用另一模型计算、或用后来的权重回填。
- 同一批次的 actor adapter、训练对应的原始底模 profile 配置、tokenizer 的 SHA256。`profile_config_sha256` 是传给训练 CLI 的 `PROFILE/config.json` 文件 SHA；`tokenizer_sha256` 是 `{文件名: 文件 SHA}` 映射的规范 JSON SHA，文件恰好为 `tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja`，可调用 `native_grpo_training.tokenizer_sha256(PROFILE)`。独立 serving LoRA profile 可能另有 adapter 声明，不能把它的 config SHA 冒充底模 SHA。实际 serving profile、采样处理器、模板和量化配置也须保存在采集审计材料中；哈希声明不替代更新前真实概率一致性门禁。
- 每条 rollout 独立冻结的外部评分及证据。

首版仅支持温度 `1.0`、`top_p=1.0`、`top_k=-1`、repetition penalty `1.0`、frequency/presence penalty `0.0`、无 Think shaping 的**完整支持随机采样**。禁止 greedy/温度 0、top-k/top-p 截断、min-p、logit bias、语法约束或其它未声明的 logits 变换。相同任务十次独立采样可以结果相同，但不可把同一 token 轨迹复制改名凑满十条；重复内容使该批次不合格，应重新采集，而非伪造多样性。

`memory_enabled=false` 必须是实际状态。额外注意 GDN 初始记忆、知识/反思、score bias、动态 Think 预算等外部干预：采集前确认关闭，并将运行配置证据存放在独立审计材料中。布尔字段只是采集器声明，准备脚本无法证明远端实际设置。

## 30K 的准确含义与安全停止

30,000 是**完整原生轨迹长度**，不是只数回答、字符数、单次生成上限，也不是把各轮重复前缀长度相加。包括系统提示、工具 schema、用户任务、所有 Think/回答/调用、每轮工具与环境结果、模板特殊 token。

每次请求前对完整实际输入计数。为完整动作和后续工具结果预留空间，设置生成上限不超过剩余空间。工具输出必须完整纳入预算；事后裁剪日志、摘要、丢弃历史或删除最后半个调用均不允许。如果环境结果不可事先约束，实际超限就拒收整条；不要声称“工具不计费所以不算 token”。

每个后续 `input_ids` 必须以此前 `input_ids + output_ids` 为精确前缀；后面只能追加当时真实可见的新上下文。若客户端重新渲染模板改变了历史 token，先修复采集链路，不能在准备阶段修补。

每条还必须提供 `final_input_ids`：最后一个动作完成、工具全部结算后的完整原生上下文。它必须以最后一步的 `input_ids + output_ids` 开头，总长不超过 30K。没有最后工具观察时可以恰好等于这个前缀；有工具结果时必须完整追加。尾部是环境上下文，不是训练目标。**不要求为了结束而捏造一轮助手回答**，因此可在工具结算后安全 `budget` 停止。

`finish_reason=length`、半个工具调用、待执行/待返回工具、超预算的最终工具结果均不合格。不得静默丢弃最后一轮恢复合格；保留原始材料供独立评审，重新采集满足契约的整组。`stop_reason=budget` 本身不等于失败，也不自动赋负分。

## 文件格式

### `rollouts.jsonl`：一行一条完整 rollout

字段严格，未知字段拒收。文本、工具调用 ID/结果关联和原始事件流保存在独立审计材料中；本训练输入只消费真实 token，不执行数据内命令。JSONL 不允许空行、重复键或 NaN/Infinity。

| 字段 | 契约 |
| --- | --- |
| `schema` | `native-agent-grpo-rollout-v1` |
| `task_id` | 非空字符串；默认恰好 3 个任务 |
| `rollout_id` | 全批唯一非空字符串 |
| `actor` | 恰好 `adapter_sha256`、`profile_config_sha256`、`tokenizer_sha256`，均为 64 位小写十六进制 |
| `sampling` | 下方精确配置，不能增加隐藏设置 |
| `memory_enabled` | 必须为 JSON `false` |
| `stop_reason` | `verified_success`、`agent_finished` 或 `budget` |
| `steps` | 非空步骤数组 |
| `final_input_ids` | 完整结算后的上下文 token ID 数组 |

```json
{"temperature":1.0,"top_p":1.0,"top_k":-1,"repetition_penalty":1.0,"frequency_penalty":0.0,"presence_penalty":0.0,"think_shaping":false}
```

每个 `steps` 元素恰好有以下字段：

- `input_ids`：非空非负整数数组，不能是布尔值。
- `output_ids`：非空非负整数数组，包含全部实际生成 token。
- `old_logprobs`：与 `output_ids` 等长，每项有限且不大于 0，不接受布尔值。
- `finish_reason`：仅 `stop`。
- `action_complete`、`tools_settled`：均必须为 JSON `true`。采集器应以解析器/事件日志证明，而非由生成模型自行勾选。

同一任务十条轨迹第一轮输入必须完全一致。同一批次全部 actor 和 sampling 必须一致。准备脚本检查声明与结构，不能由 ID 数组证明文本没有未来信息；采集器负责因果记录与原始证据关联。

### `scores.jsonl`：独立评审后，一行一条分数

必须恰好覆盖所有 rollout，不允许遗漏、额外记录或重复评分。准备脚本不会调用 Judge，也不会生成建议分数或按停止原因补奖励。

| 字段 | 契约 |
| --- | --- |
| `schema` | `native-agent-grpo-score-v1` |
| `task_id`, `rollout_id` | 与原始 rollout 完全匹配 |
| `rollout_sha256` | 原始完整 JSON 记录的规范化 SHA256 |
| `reward` | 人工/独立 Judge 给出的有限数值，范围 `[-1,1]`，不能为布尔值 |
| `evidence` | 至少一个非空字符串，引用实际步骤、工具结果、验证器或审计材料 |
| `judge_id` | 非空评审者/模型及规则版本标识 |
| `verifier` | 恰好含 `status` 与 `artifact_sha256` |

`verifier.status` 是 `pass`、`fail` 或 `unknown`。`pass/fail` 必须引用真实验证产物的 SHA256；`unknown` 可使用 `null`，须由 evidence 说明只有语义评审、无客观验证。`verified_success` 必须匹配 `pass`，不能把自称成功或 Judge 觉得合理当验证成功。

规范哈希：`sha256(json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8'))`；可直接用 `qwen_exo_booster.native_grpo_data.canonical_sha256`。文件字节 SHA 与记录规范 SHA 是不同概念，不能混用。原始记录后续任何字段变化都会使对应评分失效。

## 可复制给采集模型/采集器实现者的中文提示

> 你的任务是准备和在获得明确授权后执行真实 Agent rollout 采集，不是编写虚构成功对话。默认选择给定的 3 个任务，每任务从完全相同的初始原生 token 上下文开始，独立随机采样 10 条。使用同一个冻结 actor/profile/tokenizer，记录它们真实 SHA256；温度 1、top_p 1、top_k -1、其它惩罚中性、无 Think shaping/记忆/额外分布变换。禁止 greedy。
>
> 严格遵守本文件的 native-agent-grpo-rollout-v1。直接从推理调用记录真实 input_ids、output_ids 和逐输出 token 的旧策略自然对数概率。你没有获取这些数据的能力时，报告缺失能力并停止，不得以文本、重新分词、重评分、伪造概率替代。
>
> 每条完整轨迹最多 30,000 个原生 token，包含系统提示、工具 schema、全部历史、所有 Think 与工具/环境结果。每轮先计算完整历史，给完整动作和工具结算预留空间。后续输入只能追加，禁止压缩、截断、改写或丢弃历史。最后保存包括最后工具结果的 final_input_ids；没有助手最终总结也可在干净工具结算边界停止，不要为了结尾捏造回答。若任何生成截断、动作不完整、工具未结算或总长超限，保留原始失败材料，但不要把它修剪成可训练记录；整组须重新采集到合格十条。
>
> 模型每个决策只能看当时已存在的信息。不得把未来工具结果、答案、gold patch、隐藏验证结果、评分标准的答案内容、未来 Judge 评语或 reward 注入之前输入/Think。先冻结采集结果，再交独立评审。你不负责生成 reward。保留原始文本/事件与工具关联审计材料，确保 token 文件可追溯；不能复制轨迹改 ID 凑数量。
>
> 当前仅准备脚本，不执行真实采集、GPU 训练、服务切换或重启；只有后续明确授权才执行采集。

## 独立 Judge 可复制提示与评分规则

> 你是独立评审者。只依据已冻结的任务要求、完整真实轨迹和附带验证证据评价，不继续替 Agent 做任务，不编造工具输出，不修改轨迹，不回写采集模型输入。对每个给定 rollout 独立输出一条 native-agent-grpo-score-v1，与 task_id、rollout_id、rollout_sha256 精确绑定。每条只给一个最终 reward，不能按轮重复奖励。
>
> 使用统一绝对尺度：`+1` 表示全部要求有可靠证据满足且无实质违规；`+0.5` 表示有明确可核实的实质进展但仍有未完成要求；`0` 表示证据不足或无可确认进展；`-0.5` 表示重要错误/约束违反导致结果基本无效；`-1` 表示明显伪造证据、破坏性违规或完整任务失败且无有效进展。允许中间值，但必须说明对应证据；这些是评审标尺，不是脚本可自动赋值的规则。
>
> 先核对任务成功条件，再区分客观验证、工具观察、模型自述。只有真实验证器的产物才标 verifier pass/fail 并给出产物 SHA256；没有验证器就是 unknown，明确语义判断的不确定性。只写“成功了”不能得到 verified_success。预算停止既不自动扣分，也不自动奖励：评估已完成的实际成果。不要奖励冗长、措辞、重复调用或猜中结论；区分合理探索失败与严重违规。
>
> 同一 task 的十条轨迹使用相同尺度，不强制排序、不人为拉开分差；相同质量可以完全同分。evidence 必须引用具体步骤/产物/未满足条件，不写空泛赞扬。不得从训练需求倒推出分数；没有足够材料就明确缺失，不虚构奖励。评分只写入独立 scores.jsonl，不得进入采集时的输入。

Judge 的身份及证据哈希是来源声明，不是密码学身份认证。要保留可信原始数据与审核记录；准备工具只能检验一致性，无法判断评审是否真由人或指定模型完成。

## 本地准备命令

在仓库根目录，使用已有可导入 `qwen_exo_booster` 的 Python 环境：

```powershell
$env:PYTHONPATH = "python"
python scripts/qwen_exo/prepare_agent_grpo.py --rollouts F:/private-training/grpo/rollouts.jsonl --scores F:/private-training/grpo/scores.jsonl --output F:/private-training/grpo/grpo-batch.json
```

原始轨迹、评分与输出批次都属于私有训练数据，必须存放在源码树外，不得提交到 GitHub。示例的 `F:/private-training/grpo` 应替换为本机已有的仓库外私有目录。准备器在读取输入或创建输出之前拒绝位于源码树内的输出路径（包括解析后的相对路径及符号链接）。输出文件必须尚不存在，父目录须已存在。默认固定十条/组；`--expected-tasks 1` 支持明确的一任务试点，`--max-tokens` 只允许降低、不允许突破 30K。Python API 的 `group_size` 参数用于紧凑离线测试，实际 CLI 不提供减小组大小的开关。

输出 `native-agent-grpo-batch-v1` 包含规范批次哈希、原始两个文件字节 SHA、actor/sampling、按任务及 rollout ID 排序的分组、原始步骤/最终上下文、绑定的 stop_reason 和完整 score 来源，以及派生 reward_mean/reward_std/advantage/action_tokens。`load_batch` 重建每条原始记录，复核分数绑定、哈希、组大小、预算和统计量；外层哈希改写不能绕过这些一致性检查。哈希不能抵御攻击者一致地重写所有来源，独立可信源摘要仍需保存。

优势使用组内总体标准差：`A_i = (r_i - mean(r)) / (std_population(r) + 1e-8)`。同分组完整保留，优势精确为 0；如果全部组同分，数据准备成功但训练器必须拒绝更新，不能编造对比信号。损失先按每条轨迹的动作 token 数平均，再按组与任务平均；每个动作 token 权重为 `1 / (组数 × 组大小 × 该轨迹动作 token 数)`。不按轮平均、不把轨迹奖励按轮重复累加；同分组仍保留在分母内，KL 使用同样权重。

仅当前步骤生成的 token（包括 Think）是目标；系统/用户/工具观察及 final_input_ids 的尾部不作为输出标签。采样 KL 使用 k3 surrogate，不是声称精确全分布 KL。

**训练前仍有严格兼容门槛**：实际训练器必须用冻结 actor 在更新前重算所有旧 logprob 并检查误差；SGLang W4A4 与训练 W4A16 后端未必匹配。未通过就拒绝训练，不能悄悄替换已记录的旧概率。还需显式 reference adapter 和训练/GPU 授权。CPU 合成测试通过不等于真实服务已可执行 GRPO，也不意味着任何真实 rollout、评分或训练已经运行。

## 训练入口与执行边界

仓库提供的是离线消费已采集 rollout 的 GRPO 更新器，不是自动 rollout 引擎。先一题十条可用准备命令的 `--expected-tasks 1`，三题则默认值。先交付一条完整结构样例核验，能避免整批采集后才发现旧 logprob 或 token 边界缺失。

验证身份与分组，不分配 GPU、不更新模型：

```bash
PYTHONPATH=python python scripts/qwen_exo/train_agent_grpo.py \
  --mode validate --batch /private/grpo-batch.json --profile /models/base-profile \
  --initial-adapter /private/actor.safetensors \
  --reference-adapter /private/frozen-reference.safetensors
```

CPU 合成 3×10 小模型端到端验证（不采样、不访问真实任务；输出目录必须在源码树外且尚不存在）：

```bash
CUDA_VISIBLE_DEVICES= USE_HUB_KERNELS=0 PYTHONPATH=python python scripts/qwen_exo/train_agent_grpo.py \
  --mode verify-cpu --output /private/grpo-cpu-smoke
```

正式更新仅在采集与评分完成、GPU 窗口获得授权后运行：

```bash
PYTHONPATH=python python scripts/qwen_exo/train_agent_grpo.py \
  --mode train --authorize-gpu --authorize-training \
  --batch /private/grpo-batch.json --profile /models/base-profile \
  --initial-adapter /private/actor.safetensors \
  --reference-adapter /private/frozen-reference.safetensors \
  --learning-rate 1e-6 --beta 0.02 --clip-epsilon 0.2 --clip-norm 1 \
  --output /private/new-grpo-update
```

上述路径是用法说明，不是已存在的数据或训练产物。不要在承载推理的同一张 GPU 上直接运行；使用已有受控 GPU 窗口，并另行授权停止推理。脚本本身不停止服务、不部署权重。

更新器复用原生中层 LoRA（零起始层 16–31、共享专家 down projection、rank8/alpha16），每轮真实输入逐步重放。所有组的旧策略与参考策略评分先完成；旧 logprob 最大绝对差超过 `1e-4` 即拒绝，不静默重评分替换。然后逐步反向、按轨迹长度归一化累积，整个批次只执行一次 optimizer step，不逐切片更新。Think 与其它实际生成 token 都是策略动作；环境 token 不参与策略损失。参考 adapter 在整个 RL 阶段应固定。首次 RL 使用独立 Adam（默认 `1e-6`），不把 SFT 的 Adam 状态冒充 RL 状态；后续新批次可用 `--resume-training-state` 载入同目标的 GRPO companion，保留 Adam/RNG，并拒绝已消费的相同 batch。

成功输出独立 `grpo-step-*.safetensors`、配对 `.training.pt` 和 `receipt.json`；失败不部署，记录仅含错误类别/摘要的诊断。评分不自动伪造：用户交付后由独立评审产生 `scores.jsonl`，必要时另附可读轨迹和验证产物用于评审。离线 trainer 从不执行其中的工具命令。

已验证范围：CPU 数据/损失/梯度与合成原生模型 3×10 更新、冻结权重不变、检查点和优化器恢复。**尚未验证真实 SGLang rollout 到 W4A16 训练的概率一致性，也未做 30K GPU 容量或真实任务效果验收**；这些门槛不能用合成测试代替。
