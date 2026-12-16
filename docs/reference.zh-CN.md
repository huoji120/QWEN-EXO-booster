> **详细说明与历史记录存档。** 本页保留精简前的README，混有不同版本的参数、实验和验收记录；历史数字不代表当前部署或普遍性能。部署请核对当前入口脚本和实际运行配置。
>
> [返回项目首页](../README.md) · [English archive](reference.en.md) · [四机GRPO契约](native_dgx_grpo_rollouts.md)

<div align="center">
  <img src="../assets/logo.png" alt="QWEN-EXO" width="76">
  <h1>QWEN-EXO booster</h1>
  <p><strong>让 Qwen 在长任务里真正记住知识、反思错误，并跑得足够快。</strong></p>
  <p>服务端记忆工具 · 反思记忆 · 工作记忆 · 全程可观测</p>
  <p>
    <img src="https://img.shields.io/badge/license-Apache--2.0-2ee6ff?style=flat-square" alt="License">
    <img src="https://img.shields.io/badge/models-Qwen3.5--3.8%20·%20MoE-8b7cff?style=flat-square" alt="Models">
    <img src="https://img.shields.io/badge/platform-macOS%20·%20Linux-0fb5d6?style=flat-square" alt="Platform">
    <img src="https://img.shields.io/badge/backend-CUDA%20·%20MLX-61687a?style=flat-square" alt="Backend">
    <img src="https://img.shields.io/badge/built%20on-SGLang-f4f5f8?style=flat-square" alt="SGLang">
  </p>
  <p><strong>简体中文</strong> · <a href="reference.en.md">English</a></p>
  <img src="../banner.png" alt="QWEN-EXO booster">
</div>

<br>

QWEN-EXO 是一个 Qwen 混合注意力推理后端。记忆以文件形式留在服务端，由服务端自己执行的工具按需检索，而不是把命中文档反复搬回 prompt；经验不靠人手工总结，而是由服务端在任务成败后自动沉淀、由模型自己补写；每一次搜索、读取、写入和准入都能查到。

> 支持 macOS 和 Linux（Windows 请走 WSL）。支持 Qwen3.5 到 Qwen3.8 以及兼容的二次修改模型，含 MoE。推荐 Qwen3.8-27B。

## 为什么不是 RAG

普通 RAG 的代价是：命中什么就把什么塞回 prompt，知识库越大、命中越多，每轮重复搬运的上下文越脏。QWEN-EXO 不做这件事：原始文件留在服务端知识库，模型像用 grep 一样按需搜索和阅读，只有它自己决定要读的那几段才进入上下文。

| | 普通 RAG | QWEN-EXO |
|---|---|---|
| 知识形式 | 命中文档重新贴回 prompt | 文件留在服务端，模型按需 search / read |
| 检索方式 | 外部 embedding 相似度，命中即注入 | 服务端 BM25 片段提示 + 模型自己换关键词再搜 |
| 准入控制 | 相似就算命中 | 模型自己判断要不要读全文；写回长期记忆要过二元语义审查 |
| 上下文代价 | 每轮重复搬运 top-k 全文 | 每轮最多三条约 200 字的片段提示，其余靠工具自取 |
| 经验积累 | 无，或手工写 prompt | 服务端从真实轨迹自动沉淀，模型自己写工作记忆，每晚自动整理 |
| 可观测性 | 黑盒 | 每次搜索 / 读取 / 写入 / 准入留遥测证据，控制台可回放 |

每个能力都有独立边界，能够单独开关、审查和追踪。

## 一次请求的记忆链路

```mermaid
flowchart LR
    A["每轮开头<br/>服务端附加记忆块<br/>BM25 片段 ≤3 条"] --> B["模型自己决定<br/>qwen_exo_memory_search / read"]
    B --> C["服务端执行<br/>grep 式检索 · 逐文件限额 · 超时截断"]
    C --> D["结果本轮直接返回模型<br/>客户端不参与，也不碰用户机器"]
    D --> E["任务结束后<br/>反思分段分析 · 二元语义准入<br/>发布为记忆文件"]
    E --> F["每晚整理<br/>合并重复 · 修正冲突 · 删除进回收站"]
```

每轮开头服务端附加一段记忆块，说明这些回忆来自用户知识库和以往会话、与当前会话无关，其中的文件、路径、key、命令和账号不得拿到当前 agent 的工作环境里查找或使用；有 BM25 命中时列出至多三条约 200 字的片段（同一会话内不重复），没有命中时提示可以搜索。模型是否真的去搜、搜什么、读到哪一段，由模型自己决定，服务端只负责执行和记账。

长期记忆的准入使用固定二元读数：`A=通过`、`B=不通过`。每个候选只做一次 prefill，在同一答案位置读取两个 token 的 logprob；`log P(A) > log P(B)` 才通过（等价于二选项 softmax 的通过分数大于 0.5），平分拒绝。没有第三个语义选项，不生成审核文本/JSON，也不回退自回归 Judge。评分失败或结果错位时不写入、不缓存失败，并保留执行失败标记。多个候选独立审核，它省去审核答案的 decode，不省去 prefill；分数不是已校准的真实正确率。反思正文和压缩摘要仍按原生成路径处理。

### 已下线：Q×K 注意力检索与检索侧语义闸门

早期版本把文档编译成原生 K/V + Tensor Bank，用模型自己的 Attention-Q × Bank-K 检索，再逐条交给语义 Judge 审查。这条链路已在 `896957c1b2` 端到端移除：Tensor Bank、Query Probe、PMI 门控、reference Judge、Self-Ask 刷新、因果回放、记忆注入管线及其 job type、CLI 参数、托管设置与启动脚本参数全部删除（单次 −15,698 行）。

移除的理由是线上实测，不是理论判断：在真实 agentic 流量上一个小时零召回（每次刷新都是 `no_eligible_reference`），而每个事件要占用 5–35 秒 GPU——长工具调用上下文让每张规则卡看起来都词面相关，然后全被 Judge 拒掉。保留的部分是会话初始 GDN、反思蒸馏与二元准入（现用于写回长期记忆），以及每轮的 BM25 片段提示和服务端记忆工具。仓库里仍能看到 `document_ingest.py`、`knowledge.py` 等编译期代码，它们不再被任何请求路径调用（`retrieval_mode` 恒为 `file`），属于待清理的遗留件，不要按它们理解当前行为。

## 核心能力

### 服务端知识库：文件就是长期记忆

把技术文档、项目规范、API 资料或团队经验写成 Markdown 上传，它们以原文件形式留在知识库目录，SQLite 只存文件身份、标题、重复样板识别和每文件摘要，不需要编译入库。每轮开头用 BM25 给出至多三条片段提示（词、代码标识符及其 camelCase/snake_case 拆分、中日韩字符 bigram，中文不需分词器），模型自己决定要不要调 `qwen_exo_memory_search` 换词再搜、要不要用 `qwen_exo_memory_read` 读完整上下文——**知识库越大，不等于每轮多注入多少字**。

服务端记忆工具不设每轮调用轮数上限；模型可以连续搜索、读取和写入，直到正常回答或交还客户端工具。请求原有的输出 token 预算、上下文窗口和单次工具执行保护仍然有效。

![知识库](../images/1.png)

### 反思记忆：让一次失败变成下一次的起点

服务端在任务结束或客户端压缩上下文时，对已保留的真实轨迹分段分析，逐条核对行动、观察、机制、竞争解释与反证。每条经验附可打开的原始事件引用，并区分**因果已验证、有证据支持、尚未解决**。来源可核对、经验有价值且适用边界明确的条目可获发布资格（`active`），不要求根因已经验证；有证据支持或尚未解决的经验保留观察、假设、条件性建议和缺失证据，不会因此变成已确认根因或必执行规则。

最终准入复用内部二元语义评分路径：在同一答案位置读取 `A=通过`、`B=拒绝` 的 logprob，`log P(A) > log P(B)` 才设为 `active`，平分拒绝。该评分不生成 token，不使用 JSON 结论作为准入替代；此前的结构化分析仅保留证据等级、解释和精确的合并/退休提案。`verified`、固定观察数量、空缺失证据列表和证明布尔字段不再是硬门槛。引用仍须逐字匹配真实来源，目标身份和版本仍须一致；执行失败与语义拒绝分开，失败不缓存为已审查结果。

已成功分析的分段可复用，失败或未覆盖的部分可继续重试。经验按条目保留版本；替换或退休旧条目必须把完整旧条目和变更提案一起交给二元模型审查，通过后才变更。审查策略与模型身份参与结果复用键，旧规则的缓存结论不冒充新二元审核。**分析完成、任务成功和长期记忆准入是三种不同状态。**

已准入的 `active` 反思仍参与会话初始 GDN，按完整条目装入预算，并逐条带上「准入表示经验可用，不代表因果已证实」的提醒；候选和已退休条目不纳入。输入和综合反思保留证据等级、适用范围、缺失证据与条件性表述，不把支持性经验提升为确定因果。已有 active 记忆保留原准入来源，不伪造新二元审查记录。

发布后的反思不再构建向量库或原生状态：它们以带 front matter（`reflection-memory` · `outcome-*` 标签）的普通文本文件写入知识库，模型用同一个 `qwen_exo_memory_search` 就能搜到，相似旧经验改为词面检索，不再由 Q×K 提名。准入资格仍不等于模型真的读过它：只有模型自己搜索并读取的条目才进入上下文。

![反思记忆](../images/2.png)

### 工作记忆与夜间整理：模型自己写、自己改、自己收拾

除了人上传的知识，模型可以用 `qwen_exo_memory_write` 自写每日工作记忆（`work-memory/`），把根因、有效的做法、约束、陷阱和环境事实沉淀成 Markdown 笔记。这个区域是它唯一可写的地方：单文件 16 KiB、总量 256 KiB，写入按滑动窗口限频（每 10 分钟最多 30 次），看起来像密钥、token、密码或私钥的内容在落盘前就被拒绝。发现以前写的笔记错了或过时，模型可以直接 `edit` / `replace` / `delete` 修正它，而不是叠一层互相矛盾的新笔记；删除进回收站，可以恢复。除 `work-memory/` 之外的记忆对模型只读，导入的记忆永远不会被它改写。

每晚本地午夜（也可从控制台或 `POST /qwen-exo/memory/dream/run` 手动触发），被服务的模型自己当 agent 跑一轮整理：先分开列出今日与历史笔记，再搜索、阅读，然后一次一个 JSON 动作地合并重复项、修正冲突、改写、移动、创建或删除笔记与目录，直到它自己声明完成。删除进回收站，密钥类内容同样拒绝写入，每个动作都记在运行日志里（`GET /qwen-exo/memory/dream/runs/{run_id}`）。这是维护任务，走独立 lane，不会挤占前台请求。

### 人格、策略与知识分层

人格不应该和任务历史混成一锅。QWEN-EXO 把人格、PolicyData、Cognition、事实知识和反思记忆分成不同 lane：人格可以稳定地影响行为，执行策略可以持续约束工具使用，任务知识则只在需要时被召回。换任务不会抹掉人格，加载人格也不需要把一整篇说明反复复制进上下文。控制面、知识面和任务面各自可查、可替换、可回滚。

| Lane | 内容 | 投递方式 |
|---|---|---|
| 事实知识 / 反思经验 / 工作记忆 | 文件形式，每轮 BM25 片段提示 | 模型自己调 `qwen_exo_memory_search` / `read` 取回正文 |
| 执行策略 PolicyData | 版本化的团队规范与工具纪律 | 文本指令，整篇注入（不再截断，可热开关与热重载） |
| 人格身份 Cognition | 稳定身份层，与任务历史隔离 | 文本指令，整篇注入 |
| 会话初始 GDN | 启动时构建全局快照（含已准入反思），每会话 COW 固定 | GDN 循环状态 |

人格与 Cognition 不再被 `qwen_exo_max_policy_tokens`（4096）截断——一份 13k token 的人格曾只装得进前三分之一。该限制已移除（持久化配置下次启动自动丢弃遗留键），注入开关可在人格页或设置页热切换（`PUT /qwen-exo/policydata-injection`），磁盘上直接改的文件下一个请求就生效。

### 不靠堆 prompt：尽量不占用上下文

普通 RAG 的代价是把命中文档重新塞进 prompt：top-k 越大、轮数越多，每轮重复搬运就越多。QWEN-EXO 把记忆文件留在服务端，只把「哪里可能有答案」的短片段提示进上下文，正文由模型自己按需取回；能用 GDN 循环状态表达的开场记忆不必复制成自然语言，文本指令只承载需要显式可读的部分。这不是"上下文无限"的宣传，而是把有限上下文留给当前任务、最新工具结果和真正需要模型阅读的证据。

记忆块每轮附加在当轮 prompt 末尾，不返回也不存储给客户端：下一轮只从记忆块之前的状态 checkpoint 重新 prefill（实测约 1450 token 的 prompt 仍有 1024 token 命中缓存）。块体用 `<server_side_qwen_exo_memory_block>` 包裹并转义，明确声明这段由推理服务端附加、不是用户写的也不是模型说的话，提醒其中的内容可能错误、过时或互相冲突，文件、路径、key 和命令不得拿到当前 agent 的工作环境里查找或使用；片段与提示文本计入总 token 预算。已展示过的片段会在会话内记住，后续块带新的进来。同一个方向最多搜两次（第一次 + 换词或换语言再试一次），两次搜不到就认定记忆里没有这方面内容，不再换词反复搜，也不把「记忆里没有」当成回答——这条停止规则每轮写进记忆块，为的是不让模型在搜不到的方向上烧完整轮。

混合 KV/GDN 前缀复用要求相同 token 前缀和对应的循环状态检查点同时可用，并不保证每轮都命中记忆块之前的最后位置。临时后缀被删除或替换后，已经实际计算并保存的分支检查点按普通 LRU 保留；匹配时只刷新消费的末端状态及最近一个仍可用的共享检查点，不把所有祖先或整条历史永久固定。无共享用途的长冷 prefill 中间检查点仍优先淘汰，分支拆分不会复制或近似生成父节点状态。`max_mamba_cache_size` 同时供运行状态、跟踪缓冲和缓存检查点使用，不代表可缓存同等数量的完整会话。首次冷请求、真正变化的前缀、容量淘汰和排队仍会产生延迟；这项修复不删历史、不改变临时内容的持久化语义，也不要求客户端强行使用 `previous_response_id`。

Responses 的非流式 JSON 与终结 SSE 事件统一返回 `usage.input_tokens`、`usage.input_tokens_details.cached_tokens`、`usage.output_tokens`、`usage.output_tokens_details.reasoning_tokens` 和 `usage.total_tokens`。缓存计数来自实际生成元数据，不依赖 Chat Completions 的可选 prompt-details 开关；内部计费仍保留原有 `UsageInfo`，Chat Completions 的 `prompt_tokens` / `completion_tokens` 协议不变。这避免 AstrBot 等标准 Responses 客户端把非流式用量读成全零；历史上已保存的错误统计不会被这项接口修复自动回填。

### Attention Bias：有限、可审计（默认关闭）

Score Bias 可以把相关的系统规约、工具轨迹和历史证据提供给注意力路径，但它不是永久放大的"记忆开关"，而且默认关闭（`score_bias=False`、`score_bias_mode="off"`）。它支持 shadow 观察、相关性阈值、最大权重（默认 `score_bias_max=0.05`）、块数上限、年龄窗口与尾部保护：先观察模型会选择什么，再决定是否启用偏置；每次候选、权重、拒绝和实际选择都能通过 telemetry 检查。它与记忆链路相互独立：记忆走服务端工具，Score Bias 只影响当前 prompt 内部的注意力加权。

### Think 截断、工具边界与不完整响应恢复

长思考和多轮工具调用最容易出现截断、半个 tool call 或 reasoning 泄漏。QWEN-EXO 将 reasoning、tool call、tool output 和最终 output 分开处理，并对不完整响应提供受控恢复路径。即使模型在预算边界停止，也不会把半截内部思考直接冒充最终答案。

Responses 的 `max_output_tokens` 保留客户端指定的输出预算，包括1-token请求；只受服务端输出上限及实际剩余上下文（扣除完整提示词和推测解码预留位）约束。不再从预算无条件扣除BOS/EOS位置，也不把不足512的剩余空间抬高。负数在请求校验阶段返回4xx；正常耗尽输出预算返回 `incomplete / max_output_tokens`，不会伪装成 `response.failed` 或上游502。

Qwen3解析器支持模型未输出 `</think>` 时的受控工具边界恢复：跨delta缓冲完整Qwen XML／JSON工具块，核对本次请求的工具名、`tool_choice`和参数schema，再交给原工具解析器产生标准调用事件；不会另行执行reasoning文本。标签／函数前缀分块、预填充THINK、引用示例后接真实调用和迟到的结束标签均保持流式／非流式一致。代码围栏、引号、占位／畸形／未闭合调用留在reasoning，截断时不补造参数；schema引用仅本地解析，不访问远程URL。引用过滤是保守的语法边界，不是对模型意图的证明；客户端仍须保留工具授权和副作用确认。该兼容处理不启用THINK抑制、不改变推理预算或模型权重。

对于思考正文中孤立引号／反引号导致的状态歧义，Qwen3恢复路径可使用实际生成token IDs：仅当tokenizer确认真实 `</think>` 控制token，且解码前缀与已输出文本精确对齐时，才允许跨越该引用状态；其后必须紧邻完整、已声明且通过schema校验的工具调用（允许空白）。普通token拼出的同名文本、缺失／不匹配的ID、合成预算边界以及非法调用均不获此权限。Chat与Responses的流式、非流式和内部工具轮均传递真实生成证据；不重新执行思考文本，不改变其他模型解析器。未能恢复的无效候选仍保留原终止语义，不承诺消除所有仅思考响应。

服务端达到客户端思考预算时生成的 `</think>` 使用独立内部字符位置标记，不冒充模型生成token证据。流式、非流式和内部工具轮按该准确位置切换到回答，即使截断发生在未闭合引号／反引号中也不会吞掉续答；客户端请求字段不能设置此标记。

Responses 的思考预算截断独立于 Observer 和外部记忆工具，保留 EAGLE/MTP 也可执行。模型自然输出 `</think>` 时在同一调度请求内继续回答；硬预算截断则插入服务端控制边界，并在剩余总输出及上下文预算内发起回答续写，空间耗尽仍标记 `incomplete`。这不会启动自问、检索或反思任务。旧服务端策略仍支持反复思考词抑制和基于有限预算的结束标记软着陆；下述客户端手动档位仅启用固定词汇抑制，不启用软着陆。`reasoning.budget_forced.observed_tokens` 记录实际截断位置；API `reasoning_tokens` 可能计入合成边界／控制文本，不能直接等同于生成思考限额。

未开启强制自动预算时，托管设置 `default_enable_thinking` 控制未显式指定时是否思考，显式请求设置优先；`default_preserve_thinking` 控制模板是否保留历史 assistant 思考。保留历史不会恢复客户端未发送的 THINK，客户端仍须提供历史推理。

`--qwen-exo-reasoning-mode unlimited`（托管设置同名下划线键）关闭服务端默认的独立THINK硬预算和自动选档，但不覆盖客户端显式设置的上限或手动effort抑制。省略effort和客户端上限时保持原行为；自然 `</think>` 仍结束思考。总输出token、上下文容量和内部任务限制始终有效；`0`不表示无限。

#### 客户端思考上限、effort抑制与动态模式

`POST /v1/responses` 的手动 `reasoning.effort` 控制抑制起点，固定强度5，不自动设硬上限，也不启用软着陆。使用模板映射前的客户端原始档位：

| 手动effort | 开始抑制的思考token数 | Flash-Next模板档位 |
|---|---:|---|
| `minimal`（兼容 `min`） | 512 | `low` |
| `low` | 1024 | `low` |
| `medium` | 4096 | `medium` |
| `high` | 8192 | `xhigh` |
| `xhigh` | 不抑制 | `xhigh` |
| `max` | 不抑制；至少生成8192个思考token | `xhigh` |

`max` 是独立档位，不再只是 `xhigh` 的别名。Responses 使用 `"reasoning":{"effort":"max"}`，Chat Completions 使用 `"reasoning_effort":"max"`。在已生成8192个思考token之前，硬屏蔽 `</think>`、EOS和请求的停止token；达到下限后不再额外偏置结束概率，也不压制 Wait/Hmm 或启用软着陆。下限跨内部工具轮累计已接受的生成token，不计算合成分隔符，不在每轮重新要求8192。MAX还要求实际已接受的结束token及对应文本证据才能输出正文／工具动作：Think内提前出现完整工具调用或文本伪造的结束标记不会隐式切换为动作。Chat的 `separate_reasoning=false` 与该保证冲突，会被拒绝；普通档位的工具恢复保持原行为。

MAX省略总输出上限时使用模型剩余上下文，仍扣除实际输入、引擎和推测解码预留；客户端显式 `max_output_tokens`（Chat的 `max_completion_tokens` / `max_tokens`）不会被扩大。至少需要8194个输出位置：8192思考、闭合标记和首个回答token；不足时明确拒绝，视觉展开、最终padding及KV容量限制后也重新检查。此最低预留不保证完整回答能放下。MAX不能同时指定正数独立思考上限；省略或 `null` 可用。关闭THINK、无兼容解析器、字符串/正则stop、自定义logit处理器及其他冲突约束会明确拒绝，而不是悄悄取消下限。正常回答／工具grammar在思考结束后生效。控制台新增MAX选项，仅该选项不附加原8192总输出上限；其他选项保持不变。

500K部署使用独立模型profile：原生位置范围262144，保留原MRoPE布局和theta，采用YaRN×2扩展位置范围至524288，服务上下文设为精确500000。输入、思考和回答共用该额度；模型指纹及KV/GDN状态隔离，不改LoRA或PLE权重。上下文设置上限支持524288，但不自动迁移其他模型。RoPE表及长预填充临时显存会增加，CPU位置数值验证不代表GPU容量、完整500K请求或长上下文质量已经验收。

客户端在非MAX档位可另外发送 `"qwen_exo":{"max_reasoning_tokens":8192}`，正整数指定本次Responses请求的最大生成思考token数，优先于服务端模式和effort；显式 `null`取消独立上限。拒绝0、负数、字符串、布尔值、小数及未知嵌套字段。手动effort未附上限时不设独立硬预算；未传effort且未指定上限时，服务端fixed/dynamic模式保留原预算，unlimited模式保持无独立上限。`none`或显式关闭THINK优先，不会被自动选档重新开启。上限跨内部工具轮累计模型已接受的THINK，不把合成边界当成新增思考；API用量可能包含合成控制文本，不能直接拿 `reasoning_tokens` 与上限比较。

达到上限后使用剩余 `max_output_tokens` 继续回答，空间耗尽则返回 `incomplete`，不会额外挤出一个生成token。预算不是要求模型必须消耗的数量，不能绕过总输出和上下文限制。以下功能仅接入 `/v1/responses`，不要把它当作Chat Completions已支持的同名字段。

Pi（支持 `samplingParams` 的版本）：在 `~/.pi/agent/models.json` 的现有duckgpt模型条目中合并，保留provider地址、密钥及其他字段：

```json
{"api":"openai-responses","reasoning":true,"thinkingLevelMap":{"minimal":"minimal","low":"low","medium":"medium","high":"high","xhigh":"xhigh"},"samplingParams":{"qwen_exo":{"max_reasoning_tokens":8192}}}
```

打开 `/model` 重新加载，再用 `/thinking` 选档。OMP：在当前profile的 `models.yml` 现有模型条目中合并：

```yaml
api: openai-responses
reasoning: true
thinking:
  mode: effort
  efforts: [minimal, low, medium, high, xhigh]
  requiresEffort: false
compat:
  supportsReasoningEffort: true
  extraBody:
    qwen_exo:
      max_reasoning_tokens: 8192
```

重载模型或重启客户端后生效。两者均可将上限设为 `null`；选择xhigh且不设上限即不抑制、不设独立思考上限。客户端总输出预算应大于思考上限以预留回答空间。不要用extraBody固定 `reasoning.effort`，否则会覆盖客户端选档。

自动选档与模板 effort 分离：所有 JEV 自动选择的请求固定使用共享接口 `high`（Flash-Next 渲染为原生默认 `xhigh`），只有硬思考预算随 `min/low/medium/high/xhigh` 改变。这样不会因为预算切换而改写开头的 system 指令，保留相同历史的前缀缓存；不代表历史内容变化、缓存淘汰或重启后也能命中。代价是自动模式不再逐轮切换原生 effort 指令。未经过自动选档的请求保留原有模板映射。服务端私有标记区分自动请求，不接受客户端伪造，也不写入公开 Responses 历史。

为兼容当前安装的 OpenAI SSE 事件模型，响应元数据会把 `min` 写为 `minimal`，`xhigh/max` 写为 `high`，`none` 写为空；该序列化兼容不改变实际预算。服务端自动补齐的默认 effort 不视为客户端显式选择，因此不会阻止动态选档。

Responses 的动态选档与记忆链路完全分开：动态选档只把当前最后一条真实 user 消息原文交给内部 JEV（`/v1/systemone`），不再构造 canonical JSON/序列化包装，也不读取旧任务、assistant 推理或工具结果。主模型仍接收完整有效历史，两者不再强求共享同一长历史前缀。知识库关闭时不为选档构造完整工作流快照。

参考启动模板设置 `qwen_exo_reasoning_session_once=false`，且不启用自动选档。需要自动模式时可显式启用：`qwen_exo_reasoning_session_once=true` 会让新 user 任务只选一次档位，同一任务后续工具轮复用。重发完整历史不会仅因出现旧 user 消息而重新选档；相同文字在后面新增的一次 user 消息仍视为新任务。关闭此设置时自动模式每轮重评，但输入仍只含最后一条 user 消息。新会话、缓存淘汰或服务重启后需要重新选择；无可恢复用户任务时明确失败，不凭工具结果编造任务。

“强制自动思考预算” `qwen_exo_force_auto_reasoning` 在参考启动模板中默认关闭。显式开启后会覆盖客户端 effort，由 JEV 选择预算；自动选档仍只改变硬预算，模板 effort 保持稳定。`reasoning.effort_selected` 记录实际评估 token 数，`reasoning.effort_reused` 记录工具轮复用。选档不在同一流式生成中途重复，且不改变主生成 KV/GDN 缓存策略。

Responses 在单次请求内复用同一份已渲染文本、相同编码选项的 token IDs；prompt 重建后不复用旧结果，缓存不跨请求。默认特殊 token 编码与内部无特殊 token 编码分别保留。纯文本 QWEN-EXO 生成将已编码 IDs 与原文一并交给原生引擎，避免重复编码；Harmony 和多模态仍走原处理路径。该优化减少工具结果回传后的 CPU 前处理，不改变 THINK、上下文上限、工具语义或 KV/GDN 状态。

原生 Flash-Next EAGLE/MTP 在单卡、普通非混批 chunked-prefill 路径下，每个已调度的 prefill 后给已有 decoder 一个最多 8 回合的执行窗口，再继续 prefill。等轮次不等于等执行时间：长 prefill 分块可能比一次 decode 昂贵很多，原先每块只让一次 decode 仍可能让流式输出很慢。窗口按实际选中的非空 decode 回合计数，不把 overlap 中尚未完成的 prefill 等待计入 decode 时间；没有生成请求时持续 prefill，没有新 prefill 时持续 decode。每次 decode 仍执行结束过滤、内存检查及既有回收逻辑；该调度不启用 speculative mixed-chunk，不释放停放请求的 KV/GDN/PLE 状态，不改变采样、思考预算或缓存隔离。代价是冷长请求的首字可能稍晚，不增加 GPU 算力，也不保证固定毫秒级延迟。非推测后台优先级、target-only/MTP 通道切换及取消行为保持独立；PP、disaggregation、DP 同步、HiSparse、hybrid-SWA、DLLM 等未验证路径保持原行为。

同一原生单卡 EAGLE 通道在 FCFS 下，还允许当前长 chunk 的边界插入一个已命中前缀、剩余输入按页取整不超过512 tokens 的前台请求。每次最多探查8个候选；启用优先级时只处理与原 owner 同优先级的前台队列。插入后原 owner 必须先被调度前进，才可再次插入。旧 owner 仍持有 KV/GDN/PLE 和请求槽，短 batch 不把它当成自身 chunk；准入预留其下一 chunk 与剩余输出，内存检查包含该 owner。未找到可接纳的短请求时重试一次原 owner-first 流程，保留尾块剩余空间的普通批处理。显式 session/session_id（含空 ID）、prefill-delayer、层级缓存和不支持的拓扑走原路径；不为短请求撤回其他请求，也不创建第二个未完成 chunk。`QWEN_EXO_WARM_PREFILL_ADMIT` 与 `QWEN_EXO_WARM_PREFILL_RESUME` 仅记录 ID 和长度；后者也可能来自未成功插入后的原流程重试，不能直接把 resume 条数当成成功插入次数。此次上线仅观察真实请求，没有独立测试或固定加速承诺。

关闭MTP的单卡原生Qwen4（`speculative_algorithm=None`）也使用上述8回合解码窗口与512-token短尾／8候选接纳策略；能力判断独立于EAGLE resident lanes，不伪装成推测模式，也不创建停放通道。只有将进入短尾接纳且原chunk仍有未提交结果时，才在规划前提交该owner结果；受保护的decode回合继续保留overlap。原请求的槽位、下一chunk与剩余输出预留、COW清理和一次owner-first回退保持不变。该修复恢复调度能力，不提高GPU算力、不更改并发或缓存预算；真实ADMIT／同owner RESUME与完成记录才是路径运行证据，不能据此承诺固定TTFT或冷预填充加速。

此前单回合交替的一次三轮 64K 冷 prefill 与 512-token 生成重叠实验中，最长流式停顿中位数从 5.56 秒降至 1.46 秒，生成总耗时从 14.92 秒降至 10.50 秒；冷请求耗时从 5.93 秒增至 6.36 秒。该历史数据不是当前 8 回合窗口的测量。两侧均使用相同输入哈希、MTP/Graph 配置和输出上限，冷请求缓存为 0，后续热请求均命中 61440 tokens；测试期间生产流量仍可进入，因此这是该批样本的调度权衡，不是全负载性能保证或 GPU 算子加速倍率。

原生单卡 Flash-Next 的 target-only 打分与 MTP 生成在安全 forward 边界轮转：同优先级的另一通道不必等待长生成结束。切换前提交 overlap 结果并同步 forward stream，停放原 batch 与 KV/GDN/PLE/请求槽；准入仍计算停放请求、剩余输出和下一轮 decode 的内存需求，不以回收长生成状态换取打分执行。资源不足时继续原生成；不混合两种执行模式。此路径不适用于多卡、PP/DP/CP、disaggregation、LoRA、HiSparse、hybrid-SWA、DLLM、PD multiplexing 或 decode offload。

待训练结束后验证的本地候选：同优先级 target-only 长打分不再绕过上述 decode 窗口，每个打分 chunk 后允许最多8个 MTP decode 回合，再继续打分；更高优先级、取消/超时及无可运行 decoder 时保留原切换行为。仍是同一模型实例的分块交错与多请求批处理，不是在两个 CUDA stream 上同时复用 Graph 静态缓冲。未启用 `mixed_chunk` 或 PD multiplexing，未改动现有 MTP、LoRA、精确拒绝采样及形状安全回退。

同一候选把参考启动器的 decode Graph 默认上限扩展到10请求，并为1–10的小规模上限生成连续精确桶，避免9请求补齐到10；显式 `QWEN_EXO_CUDA_GRAPH_MAX_BS` 仍有效，`QWEN_EXO_CUDA_GRAPH_BS_DECODE` 可指定空格分隔的正整数桶。较大上限仍沿用 SGLang 稀疏桶。增加 Graph 可能增加启动耗时与显存，因此尚未部署，也没有宣称吞吐或延迟提升；回归与真实多路验收均待当前训练结束后执行。joint-A／INT8 的小行数限制和 breakable prefill 单请求限制保持不变，不能把扩大 Graph 桶当作扩大这些内核的适用范围。

`/v1/systemone` 在读取完整请求体后监听客户端断开，取消并等待该请求的评分、子任务和预留资源清理；正在等待准入的任务不会在调用方离开后继续派发。正常完成、断连和 handler 取消的竞态都等待 parent 清理结束，不取消其他请求。

`/v1/systemone` 可选顶层 `images` 数组支持 JPEG/PNG/WebP/GIF 的 base64 data URL（最多 4 张，单张解码后 8 MiB、总计 16 MiB）。`state` 仍为文字或 JSON；图片作为独立视觉输入，经当前多模态聊天模板和原生视觉处理器进入同一选项评分，不将 URL 字符串当作图像内容。只支持具备可验证图片占位 token 和视觉处理器的模型；不支持或缺失图像时明确拒绝，不回退纯文本判断。图像扩展后的实际 token 数计入输入用量，保持零生成输出；缓存身份包含图片内容与顺序。不改变模型原有视觉预处理设备设置。此接口扩展不代表客户端会自动附加历史图片。

JEV 不再设置独立的 32K 输入上限。评分提示词上限按后端准入计算为 `context_len - num_reserved_tokens - 2`，并受 `max_req_input_len - 2`（若配置）进一步限制：扣除评分哨兵和严格小于上限所需的位置，同时保留推测解码预留位。262144 上下文、无额外预留且无更小输入限制时，上限为262142 tokens，包含模板、问题、选项及展开后的视觉 tokens；文本与图像超限均返回413，不静默截断。

chunked-prefill 准入按实际请求槽位计数：继续执行的 chunk 复用已持有的行，不再挤占另一个空闲行的预算；停放请求仍占用并发额度，普通 prefill、PD prefill 与 DLLM 的候选列表使用相同规则。该修复不扩大 KV、Mamba 或输出 token 预算。

采样token同步只针对实际选中的TP同步组执行；单rank组（包括DP-attention子组）直接跳过collective，即使启用了grammar或 `SYNC_TOKEN_IDS_ACROSS_TP`。这避免单卡结构化输出请求触发无必要的NCCL缓冲分配；多rank仍按原有条件执行MIN归约。默认重复惩罚可由当前模型的 `generation_config.json` 设置 `repetition_penalty`（如1.05，需 `sampling_defaults=model` 并重启加载）；Chat／Responses的客户端显式值优先。切换模型时需确认新profile继承该采样配置，不能假设其他旧profile已同步。

QSA 的 decode／固定宽度 verify metadata 合并 layout 与页表更新；兼容的多步 MTP draft metadata 一次提交，仍为每一步保留独立输出，padding 使用保留槽 0。不兼容的 pool／布局继续逐步刷新。decode indexer 的 CTA 档位按 SM 数与行数选择，再遍历实际压缩上下文；512-block fast-topk 对全部候选必选的短行省略评分，只有不读取省略区域的消费者才能使用未初始化 logits，batch-invariant 模式保留完整评分与初始化。MTP draft decode 已复用 sparse selection 的路径不会重复运行 indexer。

FlashInfer CUTLASS MoE 的调优范围覆盖配置的 prefill buffer × attention-DP 大小，常规调优上限为 8192 行，同时保证不小于本次实际输入；PD decode 保留按当前行数向上取 2 次幂的行为。不改变模型精度、采样或服务容量，代价可能是更长的首次调优。未引入 `autotune_v2` 或升级 FlashInfer；CPU 回归和 kernel 解释器检查不代表真实 CUDA 数值、Graph replay 或端到端加速已经验收。

SM120 的原生 BF16 HC 在 `hc_count=4`、hidden=2560、rank=320、连续 CUDA 张量且恰好 1024 行时，保留 cuBLAS down 投影，将 up 投影、sigmoid、分支乘法和求平均合成一个 Triton kernel，避免物化 `[M,10240]` 的 up 输出。SiLU 单独计算一次；保留编译路径的 BF16 投影边界、FP32 激活／乘法和从左到右的四分支求和，不转换权重精度。仅启用实测稳定获益的 1024 行 specialization；小行数 decode、其他形状／设备／dtype／布局保持原路径，临时张量由当前 stream／Graph 独立持有。回归覆盖原编译实现、FP32 参考、换输入 Graph replay 和 residual 不变性；可用 `test/registered/jit/benchmark/bench_hc_prefill_triton.py` 复测完整 HC，而不是只计单个 GEMM。组件收益不等于端到端收益。

js4090 的这组改动已通过 143 项真实 GPU 检查（含 QSA 边界、CUDA Graph replay、MTP metadata、host KV 和 CUTLASS）及 126 项 CPU 检查、59 个 subtests。停服隔离、相同合成输入的组件 A/B 中，三步 MTP metadata 刷新在 batch 1／4 约从 `0.125ms` 降到 `0.023ms`，QSA indexer 四组样本约降低 `1.6%–4.6%`；这是组件时间，不是整体推理提速倍数。重启后两轮 14814-token 合成序列请求均正确输出相同的 404 tokens：冷请求首字 `2.82s`、首字后约 `113 token/s`；热请求命中 14400 tokens，首字 `0.386s`、首字后约 `138 token/s`。没有旧服务的同输入端到端对照，不据此声称端到端加速倍率。证据与回滚文件位于 `inference-opt-20261020/`，不随源码发布。

第二轮优化保留当前目标精度与采样算法：eligible eager、非 gathered-buffer、batch > 1 的 MTP draft-extend 在 LM head 前只选择每请求最后接受位置；Graph／gathered／单请求保留全行路径，HC hidden 与 QSA seed 仍按完整布局处理。CUDA、非 greedy、topk=1、非 rejection-sampling 的链式 target-only 采样使用轻量 JIT 内核，将拒绝候选保存在寄存器，省去完整 `[B,W,V]` 辅助清零缓冲；通用树与真正 rejection sampling 不变。这不是开启 exact rejection sampling，也不改变随机数生成与消费。

THINK shaping 复用固定 token 列布局与两个有界 pinned CPU staging 槽；每个 forward 的 GPU bias 仍是独立快照，DMA 完成前不覆盖 host 源，verify 用广播而非重复展开。Responses 在单次不可变请求生命周期内复用公共历史规范化结果；instructions、临时 memory 与 assistant 合并不进入该缓存，存储历史使用独立列表，输入或 parent 身份／状态变化时失效。

第二轮隔离验证通过 239 项 CPU 检查和 140 个 subtests、67 项 GPU 检查和 19 个 subtests；单请求 LM-head 性能保护另通过 8 项 CPU 检查和 71 个 subtests。完整 248320 词表固定随机数的 10 组合成对照输出一致，THINK 双 stream 的 20 个延迟快照检查也一致。SM120、width=4、batch=10 的采样组件在全部接受／首位拒绝／末位拒绝时分别约从 `101/111/112μs` 降至 `92/91/92μs`；合成 BF16 head 的 batch=10 约从 `0.941ms` 降至 `0.871ms`。单请求裁剪样本反而更慢，因此默认保留原路径。这些不是完整模型端到端吞吐验收；第二轮候选尚未部署，证据保留于 `inference-opt-20261021/`。

参考 [SSHdotCodes PRO6000 固定版本](https://github.com/SSHdotCodes/qwen-3.8-flash-next-pro6000/tree/1233bf628f42940ec8e4fb060fa35c1a30eecfc2) 的适配须区分格式与语义：W4A16 常驻 MoE 依赖 Marlin 布局，INT8 dense／HC 会改变目标数值。1–8 是物理 token 行数，width=4 时只覆盖至多两请求，不是八并发。默认模型仍保持原精度与采样；完整方案由下面的独立 PRO6000 preset 显式选择，不能复用原模型状态，也不能把参考仓库吞吐直接当成本分支成绩。


### 可观测性：不是黑盒魔法

一次请求到底发起了哪些记忆工具调用（参数、状态、耗时、完整输出）、哪些片段被当作提示展示、反思条目的准入 margin 与证据引用、是否发生 Think 截断、Score Bias 实际选中了哪几块，都可以通过控制台和 telemetry 查看。性能提升可以测量，错误召回可以定位，反思记忆可以回滚——**未经验证的"模型好像记住了"不会被当成事实**。

![可观测性](../images/3.png)

> 这张截图是旧版「召回轨迹」的 Q×K 一面，已随检索栈一起下线，保留仅作历史参考；新版该页逐请求列出记忆工具调用及其参数、状态、耗时与输出。

### 对话注意力诊断：方便 Agent 开发与排障

**调试 Agent，不必只盯着最终回答猜测。** 当你调整系统提示词、工具返回长度或历史裁剪策略时，可以导入真实会话，观察所选输入位置的 Full Attention 权重如何分布在各条消息和 token 块上，为上下文设计提供可检查的线索，再用实际任务结果验证改动。

- **导入更直接**：上传导出的对话，或从控制台选择保留的服务器会话／当前浏览器会话，无需手工拼接历史。
- **定位更细**：按消息边界或前 N tokens 选择诊断范围；逐消息权重条、分块热力图和原文视图配合查看，区分长工具输出的总占比与每 token 平均占比。
- **结论有边界**：高权重不等于模型理解了某条规则，低权重也不能证明它忽略了规则。诊断辅助提出排障假设，不代替任务验证器或端到端 A/B。

控制台的“注意力诊断”支持上传 ChatML 文本、`messages` JSON、Responses `input` 或 Completions `prompt`，先预览，再按消息边界裁剪到历史某一轮，显式点击运行。上传上限 2 MiB，裁剪后最多 32768 tokens；每次采样 1–4 个末段输入位置，默认从模型实际 Full Attention 层中均匀选择最多 4 个代表层，覆盖前段到最后层，也可手选 1–4 层。层号从 0 开始，不包含 GDN 层；层数不足 4 时选择全部可用层。结果可逐层切换查看消息／工具内容占比、每 token 平均占比和分页热图，不做跨层平均。切换查询位置保留当前观测层；色阶按当前层计算，跨层比较应以原始百分比为准。更多层会增加采样计算与结果传输量。

预览会用当前模型模板和 tokenizer 显示所选消息范围的实际 token 数及有效上限，超限时先禁用运行。可减少消息范围，或显式选择“使用前 N tokens”；即使第一条消息本身超长，也能诊断其有界前缀。token 裁剪直接保留原编码的前缀，不解码再编码、不补结束标记；页面明确显示排除的后缀数量。裁剪后的结果不是完整对话，末尾可能落在消息内部。

也可在“保留的服务器会话”或“浏览器会话”中选择最近记录，直接导入并解析预览，无需另存上传。服务器来源为保留的原始事件／轨迹，不是生成的反思经验；浏览器来源仅包含当前浏览器保存的有限历史。缺失、清理或截断的内容会标记为不完整，不伪造补齐。导入不会自动运行诊断。

诊断使用隔离的内部 target-only 请求，不执行工具、不写入反思记忆、不注入原生记忆、不训练或修改注意力偏置。原始 ChatML／completion prompt 保留所选前缀；结构化工具内容会投影成带身份的纯文本。若 JSON 消息中含多模态控制标记，会替换为惰性文本占位符并标明警告；实际图片、音频或视频不会被读取或分析，这不是原始多模态请求的精确重放。对话及分析结果不由诊断功能持久化。
原始 ChatML／completion 中若含多模态控制标记，会明确拒绝，以免破坏“保留原始前缀”的约定；请改用 `messages` JSON 做带警告的文本投影。结构化工具参数中的控制标记也会转换为惰性占位符。


热图是 post-RoPE Q 与实际缓存 K 重算的 Full Attention 估计：逐头 softmax 后平均，不覆盖 GDN，不代表理解或因果贡献；FP8 缓存量化可能使它与 fused prefill 内核使用的新鲜 K 概率不同。支持 CUDA 的 Triton／FlashInfer 标准 NHD KV 缓存及 eager prefill；不改变 decode CUDA Graph。其他拓扑、缓存或 prefill graph 模式明确返回不可用，不以检索分数替代。

分块热力图按“已采样查询位置 × 连续 token 块”展示，支持 16／64／256-token 块、总权重／每个已采样 token 的均值；同一层和分块设置下使用覆盖所有查询与块的统一色阶，翻页不重标。点击色块查看原文、实际采样数量、总量、均值和峰值，并切换对应查询的文本视图；未采样与零权重明确区分。来源统计分开列出原始正文、正文外标记文本、空白、其他未确认来源文本、跨界及无有效跨度 token，保留全部原始权重和总和检查，不把正文外文本统称为模板，也不将概率解释成理解程度或因果贡献。

接口：`POST /qwen-exo/attention-diagnostics/preview` 与 `POST /qwen-exo/attention-diagnostics/run`。该功能需要控制面和模型 worker 同时加载支持版本；仅更新静态页面不会使采样后端生效。

### 服务器会话管理

控制台“服务器会话”（`#/server-sessions`）提供按会话 ID 搜索、分页、单条删除、跨页勾选删除和清空全部。列表显示更新时间、事件数、保存载荷大小估计、快照数及忙碌状态；删除需要明确确认，清空全部不受当前搜索或分页限制。正在处理请求或写入反思来源时保守跳过忙碌会话，不中断推理。

删除范围是该会话保留的事件日志、所有来源快照及内存轨迹／待反思来源；删除后不能再从这些记录导入诊断或重新反思。已发布的反思记忆文件、知识库文件、人格与 Cognition、正在服务的 Responses 状态和浏览器聊天记录保留不变。这不是遥测、分析缓存或备份的完整隐私清除；SQLite 空闲页可供后续复用，但文件不一定立即缩小。客户端后续重新发送历史时可以产生新的保存记录。

接口：`GET /qwen-exo/server-sessions?limit=25&offset=0&q=`；`POST /qwen-exo/server-sessions/delete` 接受 `{"conversation_keys":["会话 ID"]}` 或 `{"all":true}`，返回已删除、忙碌跳过和已不存在的列表。仅属于现有控制面，不对公共 `/v1` 网关开放；需要后端加载支持版本。

## 实测

### DeepSWE 记忆召回 · GraphQL SWE：18 轮收敛到满分

> 下表是 2026-08 的运行记录，当时仍使用 Q×K 检索 + 语义闸门；该栈已在 `896957c1b2` 下线，这批轮次没有在新记忆链路上重跑。保留它是为了留下真实的收敛轨迹（含回归轮），不代表当前配置复现同样结果。

| 轮次 | F2P | P2P | partial | reward | 备注 |
|---:|---:|---:|---:|---:|---|
| r1 | 12/17 | 811/811 | 0.993961 | 0 | 首轮 |
| r2 | 3/17 | 810/811 | 0.981884 | 0 | 回归 |
| r3 | 13/17 | 811/811 | 0.995169 | 0 | 恢复 |
| r4 | 14/17 | 811/811 | 0.996377 | 0 | |
| r6 | 13/17 | 811/811 | 0.995169 | 0 | |
| r8 | 10/17 | 811/811 | 0.991546 | 0 | |
| r9 | 13/17 | 811/811 | 0.995169 | 0 | |
| r10 | 14/17 | 810/811 | 0.995169 | 0 | P2P 回归 |
| r11 | 16/17 | 811/811 | 0.998792 | 0 | 最接近满分 |
| r12 | 16/17 | 810/811 | 0.997585 | 0 | P2P 回归 |
| r13 | 15/17 | 811/811 | 0.997585 | 0 | |
| r14 | 15/17 | 810/811 | 0.996377 | 0 | P2P 回归 |
| r15 | 15/17 | 810/811 | 0.996377 | 0 | P2P 回归 |
| r16 | 15/17 | 810/811 | 0.996377 | 0 | P2P 回归 |
| r17 | 16/17 | 811/811 | 0.998792 | 0 | 最后差 DSL `initialCount` |
| **r18** | **17/17** | **811/811** | **1.000000** | **1** | **满分 ✓** |

### DFLASH 推理加速

支持 DFLASH 推测解码，Qwen3.8-27B 实测接近 **4×** token 输出。

加速模型：[z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)

### 诚实边界

请求仍然有上下文上限。记忆是词面检索：换词、换语言或换关键词都可能搜不到，一条经验也不会自动出现在每一轮，所以既要给模型搜索的机会，也要接受它搜不到。反思记忆是外部记忆而非参数学习，效果依赖轨迹质量；二元准入只表示「经验可用」，不表示因果已证实，使用前仍要核对当前条件与适用范围。三个记忆工具由 QWEN-EXO 服务端提供，换成别的网关就没有它们。实验功能默认不加载，需要启动时显式设置对应环境变量（或同名命令行参数）才会启用。

## 快速开始

### CUDA

```bash
bash scripts/qwen_exo/build_image.sh
```

容器编排参考 `docker/compose.yaml`（服务名 `sglang`）。`scripts/qwen_exo/launch_js4090.sh` 与其原生入口 `launch_native_js4090.sh` 默认采用下述已验证的单张 RTX PRO 6000 Blackwell 96GB 参考配置，不再是双卡示例。不要从后面的历史／可选实验段落拼接参数；其他硬件需显式配置并重新验收，不能直接称为同等最佳配置。

内部任务按父任务继承调度类别：当前请求需要的评分与诊断留在前台；反思及其子任务使用独立的单槽 lane，摘要与记忆整理等维护任务使用独立的三槽 lane。夜间整理走独立 FIFO 队列，不与每会话反思共用组织锁。后台子任务不能自行升为前台；排队取消、超时和完成都会释放 admission。逻辑 lane 不增加 GPU 物理容量：KV/Mamba/请求槽上限仍然生效，前台可抢占后台，后台不能反向抢占。

CUDA 单阶段、非 speculative 调度在后台 prefill 分块边界交替让出前台 prefill/decode，保留同一后台 chunk owner，不缩短反思输入或输出预算。短前台 prefill 可插入；超过剩余 chunk 容量的长前台输入可能仍需等待当前后台 prefill 完成，并非任意长度请求都能立即切换。可用 `QWEN_EXO_CHUNKED_PREFILL_SIZE=2048` 调整分块；六请求部署可设置 `QWEN_EXO_CUDA_GRAPH_MAX_BS=6`，保持 decode graph 为 `full`、prefill graph 为 `disabled`。超过捕获范围仍走 eager；应以混合前后台实测和实际 decode graph 日志验证，不能从配置值推断延迟收益。

未合并 LoRA 可作为固定模型 profile 运行：在独立模型目录的 `config.json` 中设置 `qwen_exo_runtime_lora`，字段为 `schema: 1`、adapter 的 `name`、相对模型目录的 `path`、以及 `file_hashes`（`adapter_config.json` 与 `adapter_model.bin` 或 `adapter_model.safetensors` 的 SHA-256）。不修改原始权重；使用硬链接组织 checkpoint 时，不得原地修改链接文件。配置内容参与模型指纹，adapter 哈希在启动时校验。`service_launcher` 自动加载单个 adapter，TokenizerManager 在批处理规范化前给所有外部与内部请求绑定该 adapter；禁止请求另一个 adapter，以及动态加载/卸载绕过 profile 身份。更换 adapter 要切换 profile 并重启，原生状态重新构建，不能沿用另一 adapter 的 GDN/KV。已验证单卡 Dense Qwen 的原始底模在线 FP8 + 独立 rank-4 LoRA、FlashInfer、六请求 Decode Graph 捕获；这不是量化精度或模型能力提升证明。

Flash-Next 原生中层训练检查点使用独立的 `qwen_exo_native_mid_lora` profile，不走通用 PEFT 加载器。schema 为 `1`，声明 `name`、绝对路径 `adapter_path` / `base_profile`、`adapter_sha256`、`base_config_sha256`、`base_index_sha256`，以及检查点元数据中的 `base_identity`。候选目录必须使用原始权重分片的硬链接和独立 config；除该字段及经过校验的 SM120 执行标记外，不得改变底模配置。支持 TP=EP=PP=1、48 层 Qwen4Exp 主模型第16–31层：v2/rank8 与 v3/rank32 保留旧共享 down-only，v4 增加共享 gate/up/down，v5 另加全部512个路由专家 gate/up/down 的 rank4/alpha8。共享分支 alpha16；其他组合明确拒绝。rank32 按训练时相同的四个 rank8 块顺序计算并相加，B 块在启动时连续打包，不能替换成一次 rank32 GEMM。启动时验证完整 FP32 adapter，并以 FP32 计算残差、转回 BF16 后缩放相加；共享 gate/up 残差写入合并投影对应半区，发生在 SiLU／乘法之前。路由专家保留原始 NVFP4 权重，使用 BF16 解码权重、FP32 计算和完整 gate/up/down LoRA 的独立推理路径，不重新量化合并，也不注入 MTP draft。所有推理路径共享固定残差，拒绝请求另选 adapter、动态 LoRA 和原地权重更新。更换检查点须切换 profile、重启并重建对应原生状态；draft 词表映射须重新绑定候选 config 哈希，但保留 token IDs。真实验证覆盖普通/流式 Responses、六行生成、零生成评分和 target/draft Decode Graph 捕获；训练 W4A16 与线上量化路径仍有差异，这些检查不证明质量提升。

v6 Attention/GDN 推理支持从第16层到31／35／39／43／47层的完整 adapter；v2–v5 仍保持16–31层范围。加载器按元数据严格验证全量 canonical 名称、shape、连续 offsets、哈希及有限值，最大 adapter 3GiB、header 64MiB；不得只加载中间16层后忽略尾部。16–47层包含98,800个 A/B 张量，推理安装覆盖96个共享投影、全部32层路由专家和152个 QSA/GDN 投影。实际单卡部署检查核对当前 boot 的 adapter SHA 和首次应用记录；GPU kernel 兼容不等于所有训练精度与推理逐位一致。

经操作者明确选择复用现有NVIDIA PLE时，`qwen_exo_native_mid_lora`支持显式schema 2及`serving_ple`绑定（`backend: nvidia_fp8_global_scale`、绝对模型路径、表文件名与SHA256）。原checkpoint的训练base identity、config/index/reader哈希和adapter元数据保持不变；运行时PLE单独核对文件、全局scale格式、几何与实际加载路径，不伪造逐行scale清单或重写adapter身份。此模式无需复制训练记录中的PLE表，仅需其不可变身份元数据；schema 1仍执行原有严格外部表检查。SM120启动参数优先采用该显式PLE路径，不能被新adapter目录覆盖；原PLE文件不会被写入。部署验证与质量评估分别报告，不把结构兼容宣称为数值等价。

schema 2必须从已校验的实际PLE文件读取 `ngram_embedding.weight_scale`，校验标量形状、字节边界及有限正值，并在首次forward／CUDA Graph捕获前原位写入对应buffer。训练用索引可能完全不含PLE tensor，因此不能依赖主权重流补齐它，更不能保留默认 `1.0`。安装失败须回滚buffer；启动日志将实际加载值同时绑定表SHA与adapter SHA。修正错误缩放后使用新的模型指纹／状态目录，避免恢复旧错误状态；不修改PLE表文件。

DGX 改动同步到 SM120 时保留现有单卡优化，仅移植可移植的 prefill 部分：QSA 查询 RoPE 的位置最大值在一次 forward 内复用，复用 batch 时由执行入口重置；packed-varlen PLE 短卷积保留 chunk/radix 状态写回和不支持形状的原路径。必须一起同步相关 producer/consumer，不能混入未验收的 SM121 joint-A、grouped GEMM 或 CUDA MQA decode 改动。单卡验收检查主状态／tracking 状态精确一致、图重放和实际长前缀生成；卷积输出按既有数值容差比较，不据此宣称整模型逐位等价或无对照的速度提升。

原生 adapter 为显式可选：加载后的外层配置没有 `qwen_exo_native_mid_lora` 时，不访问本地 adapter profile，普通 Hugging Face 模型 ID 保持可用；字段存在但格式无效、缺少 QWEN-EXO 隔离或磁盘声明消失时明确拒绝。

`QWEN_EXO_NATIVE_LORA_MULTIPLIER` 控制原生 LoRA 的统一推理倍率，默认 `1.0`，只接受有限的 `0 < s <= 2`。主模型安装适配器前，将所有 Shared、Routed、QSA/GDN 的 FP32 B 张量复制并乘以 s；A、原始 adapter 文件和 alpha/r 元数据保持不变，报告中的 `inference_multiplier` 标明实际值。倍率在普通／融合路径及 CUDA Graph 打包前固定，必须重启生效，不能热改或沿用旧 KV/GDN 状态；draft 模型不安装该 adapter。数学上对应 s·(alpha/r)BA，但 FP32 B 缩放发生在 BF16 残差舍入前，不保证与舍入后乘 s 逐位相同。该参数不会自行恢复默认值；效果须另做同检查点对照，健康检查不代表质量提升。

`QWEN_EXO_SM120_MTP_ENABLED` 控制已标记SM120主模型的MTP，默认 `1`，仅接受 `0`/`1`。设为 `0` 并重启后清除推测解码参数，保留ModelOpt/Marlin、INT8/W4A16、BF16激活及原生LoRA精度配置；仅清空 `QWEN_EXO_SPECULATIVE_ALGORITHM` 不够，默认preset会重新启用EAGLE。关闭可释放草稿模型及推测状态占用；GPU KV自动预算会重新利用可用余量，但不会提高全局逻辑KV token上限，也不保证decode更快。验收要求算法、draft路径、步数、top-k、draft token数和token map均为空，拒绝采样关闭；draft runner/quantization继承主模型默认值不代表MTP启用。切换必须重启，不热改或沿用进程内缓存。

GPU／Host KV 分层使用 `SGLANG_QWEN4_GPU_KV_TOKENS=0`（或未设置）按启动显存预算自适应；正数会覆盖为显式槽位数。自动模式计入已驻留权重、GDN／推测状态、完整逻辑跨度的QSA元数据和运行安全余量，再按页分配原始GPU KV，余下槽位放Host。要利用关闭MTP后释放的显存，应移除启动脚本中的正数覆盖，而不是另写一个更大的固定值。两层槽位之和仍受 `max_total_tokens` 约束；这是每次启动重新分层，不是运行中扩池或迁回已有主存行。验收读取本次启动的 `QWEN_HOST_KV_ALLOCATED`，不能只看环境值或空闲显存。

测试模型本身时，可在启动环境设置 `QWEN_EXO_MEMORY_ENABLED=0` 后重启，临时关闭服务端记忆工具、提示／人格／Cognition注入、全局记忆GDN初始化和自动反思／摘要／dream。按会话显式调用的Responses压缩由独立的 `qwen_exo_response_compaction_mode` 控制，不随全局记忆开关关闭；其会话GDN种子不得访问其他会话的全局记忆。环境开关默认 `1`，仅接受 `0`/`1`；不关闭QWEN-EXO运行时、固定LoRA、普通历史、前缀缓存或客户端工具。管理接口和已有记忆文件保留，`/qwen-exo/status`报告实际状态；这不是热切换。

#### OpenAI兼容压缩与会话GDN关联

`POST /v1/responses/compact` 接收 `model`、`input`、可选 `instructions` 和 `previous_response_id`，返回标准 `id`、整数 `created_at`、`object: "response.compaction"`、`output` 和 `usage`。`output`保留裁剪窗口中的system/developer/user消息，末尾追加一个 `type: "compaction"`、含 `id` 与 `encrypted_content` 的不透明状态项。客户端不得解码、改写该载荷；它是服务端随机句柄，不是将张量或明文摘要塞入客户端。

V2入口为普通 `POST /v1/responses`：在 `input` 最后一项添加 `{"type":"compaction_trigger"}`（可选字符串或null的 `id`）。只允许一个末尾触发项；它在普通推理分发前进入同一压缩流程，不作为模型历史、不被静默忽略。V2返回 `object: "response"`，`output`仅含一个真实压缩项；`stream: true` 时等待期间发送SSE保活注释，发布后按created/in_progress、output_item.added/done、completed发送事件，所有响应快照使用同一压缩ID。失败发送error事件，不伪造完成；取消会回收尚未交付的状态。客户端将保留的真实user窗口、原样压缩项及新消息组成续聊输入，不重发整份旧历史。V1接口及其完整替换窗口保持不变。

256K配置使用历史预算262144、摘要输出上限16384、内部输出预算16384和1800秒任务期限。实际最终模板token IDs只编码一次，并检查提示词、完整输出预留、推测解码预留及调度器边界。放不下时按最早顺序删除完整历史组，保护所有system/developer与第一个user；工具调用和结果成组，未完成调用不伪造结果。受保护内容本身超限时返回明确错误，不隐式字符截断。摘要上限是token上限而非必须输出长度；摘要模型只读取裁剪后保留的历史，被删除的早期正文不会凭空进入新GDN状态。

重复压缩还保护已验证的上一份摘要：不透明项通过调用方／模型／状态校验后，以服务端可信条目位置参与裁剪保护；`previous_response_id` 则只在服务端保存的历史前缀内匹配已验证摘要，兼容字符串和output_text内容列表。客户端追加文本或伪造 `<context_compaction>` 标记不能取得保护资格。摘要自身放不下时明确拒绝，不静默删除；普通续聊的摘要文本及缓存输入不增加包装。

摘要任务通过target-only路径导出真实GDN recurrent、卷积及PLE兄弟状态，验证模型身份、布局、消费token边界和artifact后，才发布压缩项。后续请求在新prefill前继承该种子，摘要对应的KV/QSA重新构建；这是带历史条件的有损续聊，不是完整旧KV／位置状态的精确恢复，也不承诺效果必然提升。状态绑定实际认证调用方、会话、memory scope与模型；全局记忆关闭或private-only请求也可使用自己的压缩状态。

压缩导出要求调度器在规划下一批次前，先处理含 `compaction_generation` 导出任务的待完成结果；结果同步后再判断终止并复制状态，避免重叠解码提前推进计数及GDN/卷积/PLE。普通请求和reflection导出保留原有重叠策略，严格消费边界校验不放宽。Sub4API管理端压缩探测采用上述V2协议，能识别 `response.output_item.done` 中的真实压缩项；其“2xx但没有compaction item”提示也可能源于上游流内错误，不能单凭该文案判定协议不支持。

下一轮建议把返回的完整 `output` 原样作为 `/v1/responses` 的输入窗口并追加新user消息；同一运行进程也可用返回的compact ID作为 `previous_response_id`。不要同时重发旧完整历史和同一压缩项。随机句柄摘要与状态元数据私有持久化，支持同模型重启后的不透明窗口续聊；普通Responses消息存储仍有自己的生命周期。状态使用24小时空闲过期，合法续聊续期，并受16份／4GiB保留上限约束；跨key、模型变化、过期、丢失或篡改均失败关闭。单rank导出上限512MiB，活动源槽具有租约，不能被其他会话提前复用。关闭、取消或发布失败会清理未发布产物。

普通 `/v1/responses` 续接同样保留压缩协议错误：未知／过期句柄返回 `400 compaction_state_expired`，无效载荷或不匹配 lineage 返回对应 `400 compaction_*`，跨所有者返回403。已验证的压缩状态是必要上下文，准备失败不能回退到未经处理的原始项或无历史生成；其他准备异常返回脱敏 `500 compaction_failed`。只清理本次调用已取得的请求占位和状态租约，不取消同ID的其他请求。客户端应回到持有该状态的实例，或以保留的原始历史重新压缩；此错误处理不恢复未知状态，也不提供跨实例状态共享。

早期压缩上线仅做静态与就绪检查；后续错误处理修复已通过隔离CPU回归及两台推理服务器的真实请求验收：普通Responses、函数调用输出（不执行工具）、V1/V2压缩、原样opaque窗口续接、previous_response_id续接、跨所有者403与未知句柄400。24小时实际过期由CPU构造过期记录覆盖，未通过修改线上状态伪造过期。小样本验收不代表256K压缩质量或并发性能保证。


`SGLANG_ENABLE_QSA_COMPACT_PREFILL=1` 启用小 query／长 NVFP4 prefix 的选中 KV 并集 staging；`SGLANG_ENABLE_QSA_DENSE_PREFILL=1` 启用完整因果选集下的 dense FlashAttention。不满足条件时保持原 sparse 路径，开关开启不代表每个请求都命中。当前 SM120 FA4 安装还需要 cp.async kernel 的 `use_tma_O=False`、256 维 Q/K/V 使用不超 99 KiB 的 tile，并关闭不兼容的 packed-GQA ragged epilogue。依赖修复位于安装环境的 `flash_attn/cute/flash_fwd.py` 与 `interface.py`，不在仓库源码树内；重新安装依赖后必须重新验证。GPU 检查应覆盖非单位 NVFP4 scale、host/GPU 混合 KV、prefix 因果边界和 compact scratch 复用；组件通过不等于端到端提速证明。

### 可选 Engram 外挂表

`QWEN_EXO_ENGRAM_PATH` 指向预先打包的 Engram artifact；这是 Qwen3.5 路径的额外残差注入，与 Flash-Next 的原生 PLE 不同。冻结的基表和 reader 不原地修改；额外训练的稀疏表及 reader 可独立打包，未写入行读取为零。数字、符号和格式 token 不参与注入，字母 token 使用白名单门控。

Responses 请求可设置 `qwen_exo_engram=false` 关闭全部 Engram，或仅设置 `qwen_exo_engram_knowledge=false` 关闭额外训练表、保留冻结基表。两种关闭状态使用各自的 radix 缓存标签，不能复用另一注入状态的历史。`scripts/qwen_exo/build_knowledge_artifact.py` 检查完整训练覆盖、冻结基表／reader 哈希、寻址和权重有限性后打包；模型、数据、reader 和训练产物仍由操作者提供，代码发布不包含这些私有文件，也不代表 Agent 能力收益。

当前 Flash-Next 在线配置仍不设置 `QWEN_EXO_ENGRAM_PATH`，不会因合并代码自动启用 27B Engram reader。

原生 Flash-Next 知识植入使用独立的稀疏 PLE 增量，不训练或复用 27B reader。`scripts/qwen_exo/prepare_native_ple_data.py` 的 `--inventory`／`--prepare`／`--check` 只使用 CPU：按新模型实际 tokenizer／模板渲染完整会话，再切成最多 32768-token 的因果监督窗口，保留真实前两 token 的 n-gram 历史。非 assistant 标签为 `-100`，零监督记录仅计入来源清单，不生成训练窗口；原始角色和工具历史不删减。旧 heldout 可以通过 `--prior-records` 冻结整个首任务分组；这种精确首提示分组不等于已验证的语义任务独立性。

`qwen_exo_booster.native_ple_knowledge` 绑定模型配置、索引、原生表 manifest 和实际 reader 权重字节，提供零初始化稀疏增量、`off`／`real`／`shuffled` 查表与 artifact 往返。打乱只作用于同一 hash head 内的增量值，不改冻结基表。`scripts/qwen_exo/prepare_native_ple_job.py` 记录准备状态和训练硬门禁；不加载主模型、不发生成、不安装包、不自动训练。缺少精确 Qwen4Exp 可微后端或尚未验证 NVFP4 原生反向时，状态明确为 `blocked_native_training_backend`，不能拿推理成功或稀疏表自身的 CPU 梯度冒充全模型可微。PPL／NLL 只作辅助；验收还需相同 heldout 的任务成功、知识相关决策、工具有效性及知识关闭回归。数据、计划和产物必须放在公开源码目录之外。

准备器支持 `--backend-python /path/to/isolated/python`，仅在指定的已安装环境执行 CPU 元信息探测，不改在线环境。实查中，在线 Transformers 5.12.1 没有 Qwen4Exp 注册，而既有独立环境的 5.17.0 已有原生模型；但后者没有该 checkpoint 的 `modelopt` 混合量化加载注册，通用 HF NVFP4 quantizer 也声明 `is_trainable=False`。因此“有架构源码”和“能对这份混合精度 checkpoint 做冻结主模型的激活反向”是两件事，不能只改量化名称或训练标志绕过门禁。

独立后端现由 `qwen_exo_booster.native_ple_checkpoint` 和 `native_ple_training_backend` 实现，而不是修改 HF 的训练标志：严格读取原始 safetensors，保留每个专家的 NVFP4 E2M1 nibble、FP8 block-16 scale 和 FP32 global scale；冻结线性的 backward 重新按需解码权重计算输入梯度，不把全量专家 BF16 权重保存到反向图。主模型从原生 HF Qwen4Exp 的 meta 构造开始，替换专家库和磁盘 PLE 后才放置普通权重；只允许独立 delta 参数有梯度。原生 key/value 投影、四流 GR、GDN、QSA 和 short-conv 保留，窗口历史／知识模式在非重入 checkpoint 的反向重算中固定。

训练参考采用 **W4A16：原始量化权重＋BF16／FP32 激活**，不是在线 W4A4 激活量化的逐位复现；没有偷偷改路由或声称 serving 数值一致。`scripts/qwen_exo/check_native_ple_backend.py --verify-code --profile PROFILE --output PRIVATE_RECEIPT` 仅用 CPU，检查真实 checkpoint 全部文本张量映射、真实专家权重切片解码／输入梯度，以及实际混合加载器上的小型原生模型 causal loss → PLE 梯度。实测 delta 最大梯度 `0.006175774`，关闭增量与相同冻结参考完全一致，原始权重和 artifact 字节不变、原始梯度为零、optimizer steps 为零。准备计划可通过 `--backend-receipt PRIVATE_RECEIPT` 转为 `code_prepared_gpu_validation_pending`；完整模型 GPU backward、32K 显存容量及知识任务收益仍未验证，命令不会自动训练或修改在线服务。

私有两例实验可用 `scripts/qwen_exo/normalize_knowledge_cases.py` 统一 `session.messages` RL JSON 与 `steps.items` 事件 JSON；工具调用／结果和 Think 由程序保真处理，只输出结构计数和哈希，不展示正文，不执行轨迹命令或 HTML。分页缺失和未结算工具调用明确记录，不补造内容；用户提供的 HTML 可以作为第二例额外目标，但标记为用户授权的 artifact 配对，不伪称原轨迹消息。数据准备的 `--memorization-cases` 将恰好两个 case group 全部作为训练来源，没有虚假 heldout。

`scripts/qwen_exo/train_native_ple_delta.py` 仅在显式 `--start-training` 时执行 GPU 训练：原生模型／基表／reader 冻结，零初始化稀疏 delta，batch 1、一个完整 epoch、lr `1e-4`。训练行来自 source `t` 预测监督 label `t+1`，按最小出现次数 2 选择；分块 frozen-head CE 在 backward 重算，避免保存完整 `32768 × vocab` logits。CUDA 使用原生 SDPA 并禁止二次方 math fallback，实际完整窗口仍须通过资源门禁。保存进度用文件句柄写入同目录临时文件并原子替换，避免 PyTorch 隐藏临时文件名拒绝；进度、失败和未完成 epoch 不包装成成功。训练后 off／real／shuffled 用相同 source-task 标签和 BF16 导出值计 NLL，这是记忆重叠实验，不是泛化或 CTF 成功率证明。先暂停推理释放 GPU，结束后恢复推理由操作者／私有启动器负责，不由训练器强制停服务。

CUDA 训练现使用三个独立快速路径：QSA 的压缩 key／RoPE 只算一次，按 query chunk 批量评分和因果 Top-K；NVFP4 packed 权重直接传入 GPU 用 Triton 解码，256MiB 有界 packed LRU 不缓存整套 BF16 权重，路由排序避免逐专家同步；GDN 与短卷积绑定既有 FLA 的可反向 chunk／Triton 内核。只在独立训练进程绑定，不修改已安装 HF 或在线服务。FLA 必须可从训练解释器导入，缺失时拒绝悄悄回退慢路径；复用包时仅暴露 FLA 包路径，不能把另一环境整套 site-packages 放在训练环境之前。

QSA 仅接收无 padding、无缓存的完整因果窗口；非因果／非连续 mask 明确拒绝。原始 block budget 与不完整尾块保留；完全等分的 Top-K 可选择不同但等分的块，因此不宣称 tie 情况逐位一致。验证覆盖 109 项 CPU 检查、41 项 GPU codec 检查，真实专家的解码／前向／输入梯度最大误差均为 0；FLA GDN 与卷积前后向通过 BF16 容差检查。SM120 上单个热专家投影 GPU 解码约 0.036ms，32K QSA 单层索引约 0.081s；这些是组件数据，不是整轮训练时间。训练进度另记录完整窗口耗时、GPU 峰值与实际 optimizer steps，不能用短检查代替完整窗口验收。

### Flash-Next 中间层 LoRA：准备与受控实验

已采集 Agent 轨迹使用四台 DGX 的独立入口 `prepare_dgx_grpo.py` / `train_dgx_grpo.py` / `launch_dgx_grpo.py`，不运行采样或自动评分。默认三题各四条（组大小可配置），每条完整原生轨迹最多 **262,144 tokens**，包含输入、输出和工具结果；不裁剪，不将256K拆成四次64K更新。训练复用Ulysses CP4＋ZeRO-1，按完整v6/v7 Attention/GDN＋Shared/Routed adapter元数据加载。真实token IDs、旧logprob、独立评分和参考adapter必须绑定；通过旧策略重放门禁后，整批执行一次clipped objective＋sampled KL更新。默认仅CPU校验或打印四机计划，执行需显式授权；此次代码准备不代表已通过四机GPU容量或真实任务效果验收。格式、命令、分布式检查点与验证边界见[四台DGX Agent GRPO契约](native_dgx_grpo_rollouts.md)。

`PYTHONPATH=python /path/to/isolated/python scripts/qwen_exo/prepare_mid_lora.py --profile PROFILE --output PRIVATE_PLAN` 默认只做 CPU 配置／原生 checkpoint 清单检查，计划为 **32768 tokens、batch 1、零起始层号 16–31（含两端）**，rank 8、alpha 16；输出必须位于源码目录外。它不读取语料、不加载真实完整主模型、不分配 GPU、不安装包、不改在线服务，也不自动训练；`--start-training` 会明确拒绝。

加 `--verify-code` 可运行合成小型原生混合 checkpoint 的 CPU 检查：完整 HC 前缀状态与完整前向的一致性、经过上层冻结 suffix 和分块 LM loss 的 LoRA 梯度、冻结参数／原始文件不变，以及 adapter 保存／重载。只在每个选定层的 `mlp.shared_expert.down_proj` 上添加 adapter；router、routed experts、其他主模型权重、PLE、reader 和 LM head 全部冻结，32–47 层仍须传递输入梯度。零初始化 B 时 A 的初始梯度为零是正常的；检查不执行 optimizer step。缓存需要完整四分支 HC 和对应因果／PLE 状态，不能只保存混合后的 2560 维 hidden；仅对相同输入和初始状态的新序列复用，不支持 recurrent／KV 续接。

这是原始 NVFP4 专家按需解码的 **W4A16 参考后端**，不是在线 W4A4 的逐位复现，也不是所有专家常驻的训练实现。CPU 准备检查不证明真实 profile 或 32K 的 GPU 容量；必须先以实际 checkpoint 逐级运行短序列、4K、8K、32K forward/backward，记录峰值显存、cgroup RAM 和耗时。HC 字节估算不包含反向激活、mask、workspace 和优化器状态，不能当作容量证明。

`prepare_mid_lora_self_think.py --profile PROFILE --source REPAIRED_JSONL --output PRIVATE_DATA` 用真实 tokenizer/Jinja 为每个 assistant 目标保留完整因果前缀，去掉源 assistant Think，先预留完整答案与边界，再分配 Think 预算；总长度不超过 32768，不截断标准答案，不拼接脱离上下文的工具结果。任务根分组隔离 train/heldout；超长样本明确排除，实验采样上限不会截短完整准备索引。`--verify-only --output PRIVATE_RECEIPT` 是不占 GPU 的模板、答案隔离、mask 和边界检查。

针对已有推理轨迹的完整上下文 SFT，Python 准备接口 `prepare_example(..., preserve_history_reasoning=True)` 可显式保留当前目标之前的原始文本思考及全部工具结果；当前目标的原始 Think 仍由 supplied cache 单独监督，未来消息不进入输入。默认清理策略和 32768 预算不变；完整历史模式可显式准备至 262144，超预算目标保留在排除记录，不隐藏正文或截断凑合。准备上限不改变原单设备训练器的 131072 上限，也不证明 GPU 容量。数据范围变更需显式 dataset transfer，保留父 Adam/RNG，重置新数据游标。

`run_mid_lora_experiment.py` 提供 `--mode verify-cpu|capacity|experiment`。真实 GPU 需要 `--authorize-gpu`，优化器更新还需要 `--authorize-training --data PREPARED_JSONL`。实验从同一零 adapter 比较底座、空 Think 的答案 SFT、自生成 Think 的答案 SFT；两种训练使用相同模板、相同接受样本和相同更新数。生成函数只接收问题 token，按当前 adapter 每样本重新生成 Think；未闭合或越界的 Think 被拒绝。重放时问题和 Think 的 labels 为 `-100`，但整个 suffix 的 Think 计算保持 autograd，使答案 loss 可经过其状态回传。普通反向不穿过离散采样；没有 GRPO、Think token loss 或线上 adapter 接入。

长序列 SFT 必须显式使用 `--long-context`，配合 `--query-chunk-size`、`--execution-checkpoint-group-size` 与 `--offload-checkpoints-runtime`。它仅适用于完整 v5 adapter＋Adam、固定 supplied Think 和关闭评测／生成的训练；内存执行策略不修改 checkpoint 中的规范 LoRA 配置。未启用时仍拒绝超过 32768 的实际序列。`check_long_context_training.py` 是独立、需授权的数值／容量验收入口，支持短序列原生重复对照、完整长序列前后向及测试更新；其产物不得部署或当作正式续训状态。配置上限与 CPU 检查不代表 64K／128K 已通过真实 GPU 验收。

真实 RTX PRO 6000 96GB 上，完整 shared32＋routed4 v5 adapter 的 65536-token／2048-supervised-token SFT 容量检查已完成前向、反向、测试更新及精确 Adam/RNG 保存重载：单层 checkpoint＋CPU 卸载、query chunk128、packed cache1024MiB，峰值已分配约65.3GiB。两层一组的64K重计算曾 OOM，因此不能把更大的分组当作更省显存；128K尚未完成容量验收。GPU attention 回归7项和完整4K原生重复/分块对照通过既定门槛；loss一致，梯度存在原生重复本身也有的浮点噪声，不宣称逐位一致。实现固定 CUDA BF16 efficient-SDPA 前向及其已测舍入边界，完整历史仍参与梯度；内存有界不等于计算量变成线性，也不等于真实任务效果提升。

持续训练的 CPU 激活卸载使用 pageable 内存（`save_on_cpu(pin_memory=False)`）。锁页分配器会跨不同序列长度缓存大块内存：实测旧路径在样本间保留的共享/锁页驻留量从64GiB增长至107.5GiB，不能用单次容量通过证明长期稳定。隔离 GPU 对照确认 pageable 卸载保留相同 loss、梯度及一次 Adam 更新，并避免该锁页缓存累积；代价是同步拷贝可能变慢。诊断需同时记录进程 RSS/匿名/共享内存、cgroup 事件、训练阶段和已提交检查点；`-9` 只证明 SIGKILL，零 cgroup OOM 计数不能判定外部信号发送者。监控心跳不是训练进度，不应盲目循环重启。

四节点入口 `scripts/qwen_exo/run_native_pipeline.py` 通过每节点 `torchrun` 和服务端 `launch_spark_pipeline.py` 启动 Ulysses CP4＋ZeRO-1，不再按层轮流执行单样本 PP4。四节点同时处理不同 token 分片；QSA、GDN 经 NCCL all-to-all 转为部分 heads 的完整因果序列，再转回 token 分片。GDN 卷积也在完整序列的对应 Q/K/V 通道上执行，避免时间 halo 反向合并已舍入 BF16 梯度。前16层 no-grad，16–31层完整 v6 LoRA，后续冻结层仍执行输入反向；不截断历史、不拆成四次64K更新。参数梯度按全序列目标求和而非按节点数平均，规范参数名的 Adam 所有者保留年龄、RNG 和游标。各节点持久化后 rank0 才发布 `COMPLETE.json`；普通恢复使用本地 shard，显式数据切换前 coordinator 收齐校验全部 shard。`--sample-order` 及摘要绑定目标顺序，禁止重排已完成目标。

GB10 主机本地 FLA autotune 曾导致相同输入的 GDN 输出不同。训练和单机验收统一使用版本/源码绑定的 `deterministic_fla_kernels()`，每次按实际 shape 执行原 pruning，以固定规则选择有效配置，不读计时 winner、不在编译失败后本地换配置；不修改 installed FLA 或底座。`verify_native_pipeline.py reference --context-partitions 4` 仍在单机计算完整序列 attention，同时匹配 token-local 投影、逐头 QSA backward 和跨分片下一 token 的 CE 投影分组，以分离 GEMM 分组差异与通信/梯度错误；默认1保留未分组串行参考。比较覆盖同输入、同父检查点的 loss、全部活动梯度及下一步权重，只有前向一致不能放行。capacity 模式执行真实前后向和丢弃的 Adam 更新，不发布续训检查点；262144 配置上限不代表实际长序列验收。

当前固定运行时和分区图下，梯度 bucket 经标准 NCCL gather 到 Adam owner，再按 rank3→2→1→0 执行 FP32 加法；owner 复用至多128MiB的接收 scratch，避免 collective SUM 自由结合造成末位差异。检查点绑定 `context_gradient_reduction=descending_rank_fp32`，不允许恢复时静默切换求和策略。真实四机256-token验收中，49,400个参数、14,108个活动梯度、loss及梯度范数全部零数值差；这不是256K容量或训练效果证明。

训练 QSA 的确定性反向将 dK/dV 外积直接融合进有序行累加，不再物化每个 head 的 `[B,C,S,D]` FP32 临时张量；乘法和逐次加法分别舍入，禁止 FMA，保持 chunk／occurrence 次序、BF16 边界和 KV head 梯度规约。原 `add_rows_` 保留为物化对照。冻结线性层仅在 CUDA、连续 BF16、无梯度执行上下文下复用每调用独占的128行 FP32 输入缓冲；GEMM 运算符、128行及尾块形状不变，直接转换写入最终输出。可微调用保持原路径，不缓存整份 FP32 权重或跨调用 scratch。GB10 组件交替 A/B 中，所测 QSA 外积＋累加约快1.88–2.73倍并省去约256MiB临时分配，冻结投影前反向约快1.02–1.12倍，均数值一致；这些不是完整训练步的加速倍数。

正式续训可显式启用 `--training-qsa-cache-mib 192 --training-qsa-reuse-kv`：每层 checkpoint 只缓存压缩块选择，反向按已验证的 head 来源复用只读 K/V gather，并成对执行保持原顺序的 dK/dV 累加；不共享各 head 的梯度。保留原前向时，不启用 `--training-qsa-topk` 或 `--training-qsa-trim-future`。`guarded_backward` 切换使用独立的 `guard_pending` 回执与 `--training-first-update-witness`／`--training-first-update-witness-sha256`，绑定同父检查点、同输入及既有基准；首个正式更新在四节点核对前向、全部梯度、下一步 Adam/RNG 后才发布 `COMPLETE.json`，通过后同进程继续。它不是预先通过的完整数值验收，失败也不会发布未通过的更新。

一次真实176,175-token同起点对照中，该原前向配置的正式更新与基准四个 owner shard 及 `COMPLETE.json` 字节摘要完全一致；前向／反向／更新计时由2399.53秒降至1804.04秒（约1.33倍，耗时减少24.8%），其中反向由1590.43秒降至956.58秒。计时不含检查点写盘及更新后的首步状态核验；仅代表该固定运行时的一个完整样本，不代表全部样本或训练质量收益。检查只输出哈希和数值统计，不查看或展示训练正文。

GB10 统一内存上的长期训练可显式启用 `--training-allocator-reclaim-mib 8192`（默认0关闭）：只在前一计算图及梯度已释放、下一输入尚未准备的空闲边界，检查 reserved−allocated；达到阈值后同步、回收不可达对象并释放未使用的 CUDA allocator 块，不清除模型／packed 权重缓存，不改 loss、Adam、RNG、样本顺序或检查点数值契约。`training_allocator_reclaim` 记录实际回收量，`allocator_cleanup_seconds` 与训练计算耗时分别报告，评价整步性能须把两者相加。保留内存池过大可能挤压 mmap 权重／PLE 页缓存，但 reserved 字节不等于活跃张量。

同一77,442-token实际目标、同父检查点的四机对照中，两边均用显式测试专用80GiB零填充后释放的块复现高保留池；回收配置保留了全部98,800参数、活动梯度、前向、Adam及RNG的精确一致，计算加回收耗时由1156.08秒降到913.30秒（约1.266倍）。这是受控内存压力案例，不是所有样本的保证。`--verification-allocator-precondition-mib` 仅允许显式单步数值验收，正式训练禁止带入。`resume_spark_direct_fix.py` 使用暂停捕获、物理A/B证据与源码SHA恢复最新完整检查点的原游标，不做数据迁移或额外重放；独立监控和既定OOM恢复保留该性能开关。

`--training-expert-stream` 仍是默认关闭的实验选项，不因前向／梯度一致就自动启用。一次相同父检查点的26,701／77,442-token四机对照中，两组的前向、98,800参数及活动梯度、Adam、RNG均严格一致，但预取使完整验收步骤分别慢约6.1%／2.2%，因此未采用。此计时包含数值导出、缓存回收与检查点提交，不等于无导出的正常训练耗时。续训入口将基线性能开关绑定到暂停时的实际配置，精确验收后可选择保留基线；若实验未通过，独立的 `spark-unchanged-baseline-resume-admission-v1` 只允许凭物理失败证据恢复原运行时代码与原开关，不能把失败当作候选准入。预取开关采用严格布尔校验，获准后才随既有OOM恢复转发。

路由专家扩容使用 `prepare_pipeline_routed_rank.py` 显式迁移完整四节点检查点：rank4可扩到rank8／16，v7格式保留原 `.lora_A/.lora_B`，新增 `.rank_blocks.1..3` 独立参数叶子。旧权重、Adam及年龄、RNG和数据游标逐项保留；新增A按名称确定性初始化，B和Adam矩为零、年龄从零开始。`routed_alpha=2×rank` 保持原增量倍率，按rank4块顺序累加FP32残差后只做一次BF16转换；不能直接填充旧矩阵并让新列继承旧Adam年龄。共享MLP和Attention/GDN的rank及训练层范围不随此迁移改变。

`resume_spark_routed_rank.py prepare/authorize` 绑定暂停捕获、迁移、实际下一目标的四节点数值证明和完整长度容量证明；仅确认rank16内存失败后才允许选择rank8，编译／数值／完整性错误不是容量回退依据。试验更新不进入正式进度，续训仍从原游标开始；新参数会改变整体梯度裁剪范数，因此不把旧参数的后续更新强求为未扩容时的更新。物理验收源码与最终发布源码分别绑定，只允许经过审核的运行管理代码差异，不能把模型计算改动重新标记成旧证明。

内存失败回执同样绑定真实capacity启动命令、迁移adapter／state／resume及完整剩余长度普查的最大值，不能用其他试验的OOM替代。显式 `prepare-baseline` 可在rank16确认OOM且rank8验收失败时恢复原rank4；rank8的运行失败、原始owner证明失败或有关闭证明的有界超时必须分别提供可核验回执，不能伪称OOM。已经授权正式扩容续训的父检查点不能再用于回退，避免丢弃已训练的新rank块。

新入口要求显式 `--retain-latest-two`：只保留新运行最近两份完整检查点，不额外保留首份或里程碑。删除前验证两份受保护检查点的全部owner，先持久化精简裁剪回执，再删除旧payload及COMPLETE元数据，协调节点最后删除；首份需先完成独立元数据及有限性证明。loss／提交日志和裁剪账本保留，观察器与恢复器可验证已裁剪历史，但缺失或损坏最新检查点仍拒绝恢复。旧运行和迁移父断点不属于该清理范围。元数据读取仍有512MiB上限。

观察器可处理同一批清理中连续发生的多个COMPLETE删除竞态；每个消失的检查点必须分别具备有效裁剪回执，重试按不同身份和计划范围有界。无授权消失、重复身份、受保护最新检查点或owner缺失仍拒绝。

推理与验证工具按v7元数据读取全部rank块，不会只加载block0；保留旧v6/rank4格式。实验性Tensor Core／grouped-GEMM路径仍限rank4，扩容模型走完整的精确执行路径。训练验收不代表已部署推理：上线新格式仍需验证目标GPU上的读取、执行及真实接口。

`prepare_pipeline_continuation.py` 以原始目标坐标恢复真实长历史，不填充；当前原 Think/答案监督、历史 masked、完整工具单元边界不变。`run_spark_continuation.py` 需源码/数据/父检查点绑定的严格验收回执，支持容量失败有限回退和一次额外完整重放，不对身份/数值错误回退、不自动部署。私有运行目录 `STOP` 停当前及后续，`NO_REPLAY` 只取消未来额外轮；最新 checkpoint 损坏时不允许选旧 checkpoint 重做已提交目标。

worker 通过 `--precomputed-think-sha256` 绑定选定的固定 Think cache，显式切换数据也必须匹配该摘要；仅文件结构有效不足以放行。失败或停止状态重启时，若最后一次已启动尝试尚未记账，先校验最新 `COMPLETE.json` 及四个 owner shard、更新真实游标，再保留终止状态退出；不因主机观察失败而丢失已提交进度或自动重训。

`prepare_ordered_supplied_corpus.py` 用显式文件清单及 SHA 按文件、JSONL 物理行、assistant 时序准备 supplied Think＋回答监督。工具定义参与原生模板；不同轨迹中相同的目标保留各自来源身份，不做全局去重、不生成 Think、不截断历史。实际 lazy loader 验证 prepared/cache/profile 后才发布完整回执及连续 `order.json`；失败只报告固定原因码和坐标，不输出正文。每个 assistant 仍是一次更新，同一轨迹的所有目标连续训练完再进入下一条，不改成整条轨迹合并 loss 的新目标。

`run_spark_ordered_corpus.py` 将一次新数据集接在指定父批次之后：等待父控制器成功、独立 monitor 的完整终检及四份 owner 检查点，再以 `--transfer-dataset` 继承最新权重、Adam/RNG，只重置新数据游标。新源码快照必须保留已验收训练文件的原字节，只增加准备/控制/监控文件；沿用原前向 cache192＋K/V 反向复用。`--prepare-only` 固化计划，`--authorize-run --plan-sha256` 启动服务端等待任务，独立 `--monitor` 验证首次迁移和最终完整单遍。等待时不启动 GPU worker，STOP/NO_REPLAY、父批次失败或摘要变化均阻止接续；失败先核对最新提交，不自动重放。仅新 run 的已提交 payload 执行保留最近10份、每100步及首末检查点的策略：先核验更新的四份 owner 和待删除文件摘要，始终保留 COMPLETE 元数据，不清理历史父断点。

`prepare_expanded_pipeline_layers.py` 可将已提交的四 owner 原生 v6 检查点从16–31层扩到16–47层：保留49,400个旧 A/B 张量、按名称映射的 Adam、参数年龄、各 rank RNG 和数据游标；新增49,400个张量使用确定性 A、零 B／动量／step0。循环四层 owner 分配保留旧参数所有者，新增参数出生时间为父 Adam session step。迁移先核对全部物理 shard，再独立校验新绑定 pair 和分布式检查点；CPU 迁移成功不等于 GPU 数值或最长输入容量通过。

`run_spark_expanded_continuation.py` 区分不可变训练源与单独固定 SHA 的 operations bundle，固定顺序为当前批次余量、同数据同顺序的一次完整 epoch 重放、已准备的 FIX 逐轨迹单遍。`--restart-dataset-epoch` 与 `--transfer-dataset` 互斥；前者只在同数据／同顺序恢复中重置 epoch 游标，保留权重、Adam/RNG 和年龄。每个阶段均须独立四 owner 终检才进入下一阶段。

用户取消额外重放时，`run_spark_direct_fix.py` 使用独立 SHA 绑定的取消回执和新运行目录，保留旧计划／STOP／claim。启动前确认重放的全部 owner 已退出且没有任何已发布更新，并验证7460检查点及原批次独立终检；若重放已有提交则拒绝隐式回退。随后只执行一次有序 FIX 数据迁移，保留 Adam/RNG，终点10097，不经过重放阶段。复用已有独立监控、有限 OOM 策略和检查点保留；OOM 后只有尚未提交新数据更新时才重新执行 transfer，已有提交则按实际新数据游标续训。

直接 FIX 的独占 claim 绑定前序 `COMPLETE.json` 摘要和 FIX 阶段，而非取消回执的序列化字节；同一前序检查点不能通过重排 JSON 再启动一次。校验后的实际 selection 必须与计划的2637个目标一致，避免只训练扩大的语料前缀。OOM 分类从 coordinator 读取四个 launcher 日志，owner 的 failure/cgroup 证据仍在各自节点读取。

经明确授权，`supervise_spark_expanded_training.py` 在健康时仅观察，OOM 恢复只接受 CUDA OOM 或身份绑定的 owner cgroup OOM 证据，拒绝把普通 `-9`、非有限值或检查点损坏当内存不足。有限策略依次为 query chunk128→64→32，再将末层47→43→39→35→31；`prepare_pipeline_oom_recovery.py` 保留最新游标和剩余参数的完整 Adam/RNG，原检查点归档保留被移除层，不截断样本或声称数值等价。每次恢复使用新计划、源码摘要和运行目录，首个真实恢复更新及最终更新核对四 owner；不为健康训练重复加载模型。元数据读取上限为128MiB，以容纳98,800叶子的检查点，仍拒绝超界输入。已知控制器元数据上限故障只能通过显式 SHA 绑定修复授权从最新完整提交接续，不伪装为 OOM，旧 claim 和失败记录均保留。

DGX Spark 隔离评测入口为 `scripts/qwen_exo/serve_dgx_eval.py`：使用无 PRO6000 SM120 标记的原始基座和完整 native LoRA，保留 EAGLE 3/1/4、精确拒绝采样、FP8 KV、Marlin 非适配专家、原生 routed-LoRA 和 decode CUDA Graph。SM121 的 QSA decode 使用 FlashInfer 明确支持的 XQA 自动后端，稀疏 prefill 采用 SM12x 共享内存安全 tile；不解除188-SM persistent HC 的硬件保护。入口关闭全部外部记忆、THINK 词语压制和结束思考偏置，但仍允许模型生成 THINK。`--prepare-only` 只解析配置、不申请 GPU或创建runtime目录；正式启动先检查目录可写和独立密钥注册表。API key 使用 `ApiKeyStore.create` 签发，不能只设置静态 `--api-key` 就假设动态注册表会接受它。

SM121 dense INT8 profile 启用时，scheduler 和 model runner 在任何磁盘、分布式、tensor 或 IPC 在线权重更新副作用之前明确拒绝；该保护不依赖 draft map 或 head-TP。更换检查点须重启并一起重建 INT8 权重及 scales，不能把 BF16 数据直接复制进既有 INT8 storage。

GB10 优化保持显式启用。`--sm121-kernel-candidates`（shell 为 `DGX_EVAL_SM121_KERNEL_CANDIDATES=1`）开放1024行 BF16 HC prefill、1–8行 LoRA joint-A，以及 native residual 的 GDN LoRA epilogue。额外的 `--sm121-joint-a-prefill` / `DGX_EVAL_JOINT_A_PREFILL=1` 为128–1024行启用联合 A，保留逐 rank8 的 B 投影、加法顺序和 BF16 边界，但明确允许 FP32 舍入差异。实际7379全部124个相关投影、边界与三种输入幅度共877组通过：最大 FP32 绝对差2.3842e-7，最终 BF16 相对L2最大1.3636e-5；不是整模型逐位一致证明。原SM120门槛不变，额外 hooks 或不支持的设备/形状仍用标准路径，不解除188-SM HC保护。

`--draft-vocab-map FILE`（shell 为 `DGX_EVAL_DRAFT_VOCAB_MAP`）默认使用独立 BF16 草稿 head，只计算所选词表行；target head 和 draft logits/q 的 target-ID 坐标仍完整，保持 classic p/q exact rejection sampling。`prepare_draft_vocab_map.py --rebind-map OLD_MAP --model-path PROFILE --output NEW_MAP` 要求 tokenizer 字节哈希及维度一致，并保留来源链。7379 map 为97,800/248,320行，默认额外 BF16 权重约477.5MiB；GPU 检查覆盖换输入 Graph 和 map 外 target residual，行数减少不等于整体加速比例。

进一步独立开关为 `--sm121-persistent-moe` / `DGX_EVAL_PERSISTENT_MOE=1`（仅无 adapter 专家、1–8物理行，按实际occupancy调度、Graph私有arena）及 `--routed-finish-fusion` / `DGX_EVAL_ROUTED_FINISH_FUSION=1`（native routed 的 M≤4 split finish＋activation，保持各 FP32/BF16 边界）。7379已通过 persistent 的9项/55子用例及 routed 的20组实际适配器对照。`--mtp-steps` 的验证宽度为 steps+1，启动前必须小于等于模型 `indexer_compress_ratio`；当前ratio4不支持width8，不能仅删掉后端guard跨越候选环边界。

`build_sm121_dense_profile.py` 生成独立 `qwen_exo_sm121_dense_int8` 模型配置：原始权重、完整7379 adapter和PLE不改写，运行时仅将白名单 main dense/head 转为G128 INT8；这与原BF16模型精度不同，不启用PRO6000整套SM120配置或INT8 HC。SM121的M1–32使用单次launch的≤8行MMA分块；SM120仍限制M1–8。128–1024行、输出宽度1280–32768的合适形状用融合解量化prefill，省去中间BF16权重矩阵；小通道、巨大head及大M窄输出保留cuBLAS。tile由离线105组真实权重对照确定，线上不自动调参。

`--sm121-draft-int8` / `DGX_EVAL_DRAFT_INT8=1` 必须搭配独立INT8配置与草稿词表：直接复制已量化target head的所选q/scale，不再次量化、不保存所选BF16副本，不改target head或classic p/q拒绝采样。97,800行的权重与scale驻留从500,736,000降至254,280,000字节；1–4行组件实测2.1–2.7倍，不能视作整机提速。实际GPU验收覆盖源权重不变、换输入Graph及词表外target residual；较大草稿批次不承诺加速。

原BF16目标模型阶段的回环对照采用同一权重、温度0、292输出token、每种输入3轮：60-token短输入的流式区间近似解码率中位数由36.27升至43.53t/s，TTFT由0.597降至0.467s；6607-token输入TTFT由19.839降至19.495s。这是INT8配置切换前的记录，并未达到单路100t/s；不把多路合计或GPU算子时间冒充单请求吞吐。分阶段 Torch profiler 导出后发生析构段错误，后续验收使用不带profiler的干净重启。

后续独立INT8配置的同请求、同输出哈希对照：本轮执行优化将短输入解码中位数52.72→55.01t/s（约4.3%），6607-token输入TTFT20.073→19.654s，长输入后的解码51.73→54.26t/s。每项3轮、292输出token；仍未达到100t/s，不以组件倍率推算整机收益。最终源通过98项CPU/125子用例、10项GPU回归、8项短请求/工具及2项长上下文合成检查，并重新验证公网四路请求、默认THINK和真实`response.completed`；这些不是完整下游评测质量证明。

后续候选默认关闭。`run_isolated_mtp_sweep.py` 默认只生成计划，用同一输入对照 MTP 步数 1/2/3 和全词表/指定草稿词表；不修改在线服务。`--ple-raw-cache-mib` 控制每个 PLE reader 的行缓存（最多 4096 行）；热页下重复读取有收益，高未命中率可能更慢。`--ple-mmap-advice random` 是单独的 Linux 随机访问提示，未证明能改善线上延迟。`--sm121-breakable-prefill` 仅为符合条件的单请求 1024-token 块启用分段 Graph，不能据此推断模型级 KV/GDN/PLE 等价。MoE 的 `--native-routed-input-reuse` 在组件对照中没有稳定收益；`--native-routed-tensorcore` 改变累加顺序且实测更慢，两者均不建议随重启启用。当前原生 LoRA/INT8/PLE/草稿头组合仍仅支持 TP1/EP1。

`--native-routed-grouped-gemm`（`DGX_EVAL_ROUTED_GROUPED_GEMM=1`）按专家与原槽次序稳定分组。在 SM121、M64–1024 下，16 行 tile 内至少有 8 条有效路由才使用 BF16 矩阵乘法；稀疏尾组保留原投影。稳定次序避免同一路由在不同累加方式之间漂移。7379 的第 16、31 层实测：M1024 均匀路由约 2.58 倍，集中到 16 个专家时约 3.79 倍，M64 均匀约 0.97 倍。这里是含分组开销的算子速度，不是整机解码速度。累加非逐位等价；单请求 MTP 的 2–4 行验证仍走原路径。验收工具为 `verify_gb10_grouped_gemm.py`。

同一 GB10/7379 对同一组输入分别测 MTP 1、2、3 步，以及 3 步加分组 GEMM。每种配置测试短计数、短代码和约 6.7K token 的长输入，各三次，全部未命中前缀缓存。3 步的计数解码中位数为 54.89 tokens/s，1/2 步为 35.66/45.69；代码样本 2/3 步接近。分组把长输入首字中位数 20.72s 降至 9.86s，但后续解码约 53 tokens/s 不变。36 次测量的匹配输出哈希一致；代码样本上限 128 token，不是完整任务质量验收。默认保持 MTP3、分组关闭，不承诺单路 100。

7379 四副本最终部署显式开启分组 GEMM，保留 MTP3、mmap PLE 和原适配器；CLI 的默认值不变。滚动维护通过池数据库的 `draining` 序号阻止新提交，已绑定请求不会被改投别的模型。SQLite 保留归属，不保存模型进程中的 Responses 历史；后端重启或历史过期后，旧 `previous_response_id` 可能返回 404。训练占用全部 GPU 时保留入口并返回 503，不伪造推理结果。

已暂停的截断目标补训使用 `resume_spark_truncated_replay.py`：首先在已准入的 `root/source` **之外**以 `--prepare-only` 绑定原计划和最新 `COMPLETE` 两个 SHA256、验证四个实际 owner 与原 89 项次序。再用新计划 SHA 和 `--authorize-run` 运行，保留旧 STOP 与失败回执；同数据集不设置 `--transfer-dataset`，从 7379/游标 8 只做 81 个新更新，到 7460/89 即停。`monitor_spark_replay.py` 可独立运行到终点：`monitor/status.json` 报进展，`final.json` 仅在四个 rank 的连续提交、Adam 年龄及全部最终分片校验通过后写入，错误写 `failure.json`。不得将启动回执当成训练完成。

**GB10 并发与单请求分开部署。** `scripts/qwen_exo/serve_dgx_replica_pool.py` 只监听回环，按实际在途请求把独立任务分给 2–4 个相同模型副本。保留 `--primary` / `--secondary` 为固定序号 0/1；可重复添加至多两个 `--additional URL`，依次成为序号 2/3。SQLite 原双副本 ownership 表自动在同一事务内迁移，保留原认证身份与响应/缓存归属；端点按序号持久保存，只能追加，扩容后不能删除、替换或重排已有端点。每个副本有独立 runtime 和四个请求槽；`previous_response_id` 与 `prompt_cache_key` 按认证身份持久绑定。副本不可用时新请求可选健康副本；已有会话不迁移，不重放已发请求。公网仍使用原 `/dgx-eval/v1`。多条独立请求的合计 tokens/s 不是单路解码速度。

**PLE 放置**：`DGX_EVAL_PLE_PLACEMENT=mmap` 是默认磁盘模式；`gpu` 常驻原始 FP8 行与原始 FP32 行 scale；`sharded` 可让模型机不驻留表，由一台或两台专用 GPU 按行归属查表。后两者要求 `DGX_EVAL_PLE_MANIFEST_SHA256`。`gpu` 的 `DGX_EVAL_PLE_GPU_MIN_FREE_GIB` 默认 8；真实表载荷 52,480,251,904 字节，GB10 统一内存还要容纳模型、KV 和临时分配。不要把空卡的整表测试当作与完整模型共存的容量证明。分片另需 `DGX_EVAL_PLE_SHARDED_CONFIG`、配置 SHA256 和显式只读私有目录映射；在指定私网使用 `python -m qwen_exo_booster.ple_sharded_worker`，专用密钥文件权限 0600。启动验证并加载后查表不读分片文件，结果通过带认证的 TCP/CPU 中转（非 GPUDirect、非加密公网协议）。完整配置与有限验证命令见 `scripts/qwen_exo/run_gb10_ple_placement_gate.py`。`verify_gb10_head_tp.py` 单独测量跨机输出词表分区；这不等于整模型 TP，不能用组件或查表速度承诺单路 100 tokens/s。

`prepare_dgx_eval_profile.py` 从完整四分片 checkpoint 重组 adapter，基座权重保持同 inode；运行它时 base/output 必须处于同一可硬链接的文件系统挂载，不能改用逃逸 profile 目录的 symlink。`run_dgx_eval_server.sh` 保留训练基座和 PLE 的绝对路径、独立 runtime 与缓存；`run_dgx_eval_tunnel.sh` 仅建立回环反向 SSH 转发。两个 user systemd unit 独立托管，推理启动失败不自动恢复训练；训练恢复必须依据暂停回执和最新 COMPLETE，不能从旧游标重训。`dgx_eval_nginx.locations.conf` 包含在现有 HTTPS server 内，将 `/dgx-eval/v1/{models,chat/completions,responses}` 转到专用回环端口，其他评测路径404；沿用主server的认证头规范化、HTTP/1.1与无缓冲SSE。密钥和公网地址不写入源码。

需要只补训旧64K截断样本时，`run_spark_truncated_replay.py` 从原64K数据的 `removed_message_indices` 选择目标，而不是按当前长度或当前进度猜测。先用当前任务目录的 `NO_REPLAY` 取消原全量追加，再通过独立目录的 `--prepare-only` 生成并分发完整256K历史子集，使用返回的 `--plan-sha256 --detach` 启动等待任务。它不停止当前训练，只在父任务成功完成且最终四个 checkpoint shard 校验通过后接续最新 Adam/RNG，子集仅训练一次。当前数据筛出89个旧截断目标、排除99个未截断目标；所选完整版本均无历史裁剪。该补训任务不向128K/64K回退；容量失败保留已提交进度并停止，避免再次用截断样本补训。父任务失败、来源变化或重复启动均拒绝执行。

训练分支仅支持 `--arms self_think_sft`，或按 `self_think_sft ordinary_sft` 顺序执行匹配对照；单独 ordinary 或倒序配置会在模型分配前拒绝，避免使用尚未产生的接受样本集合。

共享专家 LoRA 的 A/B 参数与 Adam 状态使用 FP32，残差结果仍保持底座激活精度；这降低 BF16 小更新舍入风险，但不保证 MoE 路由或行为不会退化。路由权重冻结不等于路由选择不变，因此报告同时保留每层专家计数与逐 token 路由哈希。FP32 adapter 使用独立版本元数据，旧 dtype／身份不匹配的文件明确拒绝。

离线训练入口另支持 `--target-modules gate_proj up_proj down_proj --rank 32 --alpha 16 --first-layer 16 --last-layer 31`。目标必须是 gate/up/down 标准顺序的非空子集，扩展目标仅接受 rank32；默认仍为旧 down-only。扩展 adapter 使用严格的 `native-mid-lora-shared-mlp-v4-fp32-block8` 元数据与 `config.target_modules`，目标顺序为层号递增、层内 gate/up/down，每个目标依次 A/B。rank32 保留四个 rank8 块的有序 FP32 残差求和，然后转换底座 dtype 并乘 alpha/rank，不替换为单个 rank32 GEMM。新增 B 为零；旧 down-only rank8 v2 与 rank32 block8 v3 元数据保持不变，不能把旧非 block8 rank32 文件冒充 v3。`--mode verify-cpu` 配合上述 targets/rank 会额外准备小型原生三投影梯度、零 B、保存／重载检查；不等于真实 GPU／上线验证。

扩展参数的 Adam 出生时间使用状态文件 `progress.parameter_step_offsets` 的完整参数名映射：恢复、每次保存和最终检查要求 `parameter.step = optimizer_session_step - offset`。原 down 参数 offset=0；例如会话 Adam 第1243步新增 gate/up 时，其 step=0、动量／方差为零、offset=1243，后续检查点继续保存该偏移，不伪造新参数已经训练1243步。缺少映射的历史状态按全零偏移处理，显式映射缺项或越界则拒绝。权重／状态迁移必须独立准备，运行入口不会静默扩展旧文件。

可选 `--routed-rank 4 --routed-alpha 8` 在所选16–31层的全部512个 routed experts 的 gate/up/down 增加独立 FP32 LoRA，保留共享三投影 rank32/alpha16，router 与底座仍冻结。v5 元数据严格区分该扩展；参数顺序为全部共享目标在前，再按层／专家／gate-up-down 排列 routed A/B。不物化全专家批量梯度：只有实际执行路由的专家应有梯度，未执行者必须 `grad=None`，Adam 权重、动量、方差和年龄均不更新；已执行专家缺梯度仍报错。

v5 状态另保存完整 `parameter_birth_steps` 与仅 routed 参数的 `parameter_inactive_steps`，要求 `offset = birth + inactive` 且 `Adam step = session step - offset`。共享 down 的0、gate/up 的1243偏移保持不变；例如在会话1696新增 routed 参数时，出生1696、Adam0、动量零，未选中一次才增加一次 inactive/offset。梯度有限性与最大值汇总避免逐专家 GPU 主机同步，裁剪仍使用原 L2 数学。

`--restart-dataset-epoch` 仅允许与父状态相同的 prepared SHA、相同固定 Think 缓存及数值配置，要求新游标0，不能与 `--transfer-dataset` 同用。它重置本轮 accepted-index 列表而不是模型或 Adam；每个新检查点的 `dataset_epoch` 保存轮次、父状态路径／SHA、adapter SHA、父游标与累计／会话步数，继续普通断点恢复时保留这些来源。新增专家和重放轮次不等于训练已开始：仍需受控窗口中的真实零增量、选中／未选中更新与恢复、短序列及32K GPU 资源门禁，以及首个真实数据更新证据；没有服务加载器变更或自动部署。

`prepare_routed_mid_lora.py --parent-receipt PRIVATE_PARENT_RECEIPT --output PRIVATE_OUTPUT` 在 CPU 上校验并保留已归档 v4 权重、Adam 和 RNG，生成 v5 新专家 A／零 B、Adam0 及独立参数年龄元数据。`verify_routed_mid_lora_gpu.py --root PRIVATE_ROOT --authorize-gpu` 另外需要匹配 root 的批准文件，先验证零增量 logits 和 router 不变，再执行256 token及实际最长32K样本的 forward/backward/Adam 检查；测试更新丢弃，不写入正式训练进度。512专家×16层的三投影 rank4 新增314,572,800参数，不能只按每token的Top10估计优化器和检查点大小。保持最近10份＋每100次新更新＋最终检查点时，须在启动前计算磁盘余量，保留所有历史父检查点。

`--attention-rank 16 --attention-alpha 16` 在完整 v5 MLP adapter 上追加同层段 Attention/GDN 投影，使用 `native-mid-lora-attention-gdn-v6-fp32-block8`。全注意力层为 q/k/v/o（q 包含输出门控），GDN 为 in_proj_qkv、in_proj_z、in_proj_a、in_proj_b、out_proj；不训练离散 QSA indexer、卷积、A_log/dt_bias、router、HC、PLE 或 LM head。`prepare_attention_mid_lora.py --parent-adapter V5 --parent-state STATE --output PRIVATE_DIR` 只在 CPU 上迁移：保留旧参数／Adam／RNG／数据游标，新增参数按目标名确定性初始化 A、B 与动量为零、Adam 年龄为0；不重放已完成样本。随后从迁移后的成对文件恢复，显式传入上述两个 CLI 参数。

GDN 的 TP 拓扑校验读取 `layer.linear_attn.attn_tp_size`；外层 decoder 没有该字段不代表分片。上线验收比较实际服务配置，允许 `applied_at`／`healthy_at` 随正常启动更新；候选启动异常或自动回退到其他模型时应立即停止，避免新 draft map 与旧模型混用。

原生 v6 推理的兼容融合不合并或重新量化 LoRA 权重：共享 MLP 保留原 INT8 gate/up/down 投影，将 gate/up 的 LoRA 收尾与 SwiGLU 融合；GDN 适配层保留原 gated RMSNorm 和主投影，将两块 rank8 的 FP32 和、BF16 转换／缩放／残差加法融合。自定义 hook、非标准 activation dispatch 或不支持的布局走原始路径，不能跳过额外行为。通用 `disable_shared_experts_fusion` 仍用于控制把 shared expert 并入 packed MoE 的另一条路径，不能据此判断原生 shared-LoRA 融合是否执行。

路由专家推理按规模选择执行路径：1–40行使用合并 gate/up A、主投影和 epilogue 的 decode 实现，覆盖四验证 token 的 EAGLE 最多十请求；64–1024行使用 GPU 直方图／前缀和／scatter 分组，每个专家小组共享解码后的权重，缺失行不计算。41–63行及更大调用保留有界64-token分块路径。扩展行数只改变独立 route 网格，保持原 NVFP4、LoRA 插入位置、BK256／四 warp FP32 归约、BF16 边界及稳定专家归约，不扩大 Attention/shared joint-A 的形状范围，也不自动扩大 CUDA Graph 批量上限。`verify_routed_decode_fast.py` 的可选形状范围同步支持1–40行；本次9–40行扩展按授权采用真实流量观察，未运行独立数值对照或基准，不能由请求正常完成推断逐元素一致性或固定加速比例。

SM120 关闭 TF32 时，无梯度、连续二维输入另可合并 LoRA 的 A 投影，B 投影仍按原 rank8 块计算并保持 FP32 求和顺序：Attention/GDN 的 rank16 仅接纳1–8行与精确1024行；共享 MLP 的 rank32 接纳1–8行，精确1024行仅接纳 gate/up，down 保留原路径。其他形状、设备、TF32 或有梯度调用不使用该合并。路由 decode 的 SiLU 与乘法共用一个内核，但两次 BF16 舍入均保留。更宽专家分组、打包读取、循环展开及复杂 down 融合不因理论上减少工作就自动启用；须通过实际权重的零差异、图回放和完整请求性能验收。

分组 prefill 的 route-group 容量使用 `floor((C + 3*min(E,C))/4)`，其中 C 为 route 槽数、E 为专家数；有效 route 数不大于 C，每个非空专家最多补3个槽，因此该上界包含重复专家和 padding，而不改变非空组的运算。1024行／top10／512专家时容量由3071降到2944；减少的是空工作块，不是等比例的推理时间。无梯度、连续 CUDA BF16 输入的组合 Attention/GDN 投影在一次调用内复用一次 FP32 转换；子模块自定义实现、全局或子模块 hook 存在时保持逐投影转换，既不跨请求缓存张量，也不改变 GEMM、归约或舍入边界。此次按真实请求观察上线，未进行新的独立数值或性能测试。

磁盘 PLE 的 Qwen4 可显式试用 `QWEN_EXO_QWEN4_EXPERIMENTAL_BREAKABLE_PREFILL=1`、`QWEN_EXO_CUDA_GRAPH_BACKEND_PREFILL=breakable`、`QWEN_EXO_CUDA_GRAPH_BS_PREFILL="128 256 512 1024"`。这是分段 prefill graph，不是 full-prefill graph：当前仅接纳单请求、普通 target EXTEND、精确 token bucket；动态 PLE/QSA/attention 保留 eager break，draft prefill、多请求混合、非精确桶和不支持的诊断／多模态请求保持 eager。EAGLE target 的 Mamba tracking 三字段必须分配并刷新，PLE 缓存 checkpoint 不能只更新 working slot。

启用 Observer 的请求保持 eager prefill，即使没有附加 span 或诊断数据；不能因图捕获跳过该请求的 prefill 观察和后续 decode 观察槽初始化。

数值验收分别记录组件误差、相同路径重复性、图状态与真实请求结果。现有 routed MoE 计算可能产生同路径重复差异；不能将冻结 routed 输出的诊断证明称为整机逐位等价，也不能只凭图捕获成功宣称速度提升。性能结果必须来自移除诊断插桩后的实际运行路径。

`verify_attention_mid_lora_gpu.py --root PRIVATE_ROOT --authorize-gpu` 比较真实 v5/v6 的零增量 logits，验证256/4K/8K和完整近64K样本的新增投影梯度与测试 Adam 更新；测试更新丢弃，不能当作正式训练步。v6 推理同时要求新加载器与 GDN 公共输入投影回调：融合 QKVZ/BA 后应用增量，适配层关闭融合 norm/output 以取得真实归一化输入，其他层保留融合；因此可能增加推理开销。CPU 检查不替代实际 GPU 容量、完整在线生成或任务质量验收。

CPU 迁移入口为 `scripts/qwen_exo/prepare_expanded_mid_lora.py --adapter OLD_ADAPTER --training-state OLD_STATE --adapter-sha256 OLD_ADAPTER_SHA --state-sha256 OLD_STATE_SHA --output PRIVATE_DIR --seed 193`，输出 `initial.safetensors`、`initial.training.pt` 和 `receipt.json`，不加载主模型、不执行优化器更新、不修改旧文件。新增初始化与状态迁移不代表训练已开始；v4/v5 推理要求相应的完整加载器及路由专家内核通过 GPU 检查；仅准备完成不授权部署，旧加载器仍应拒绝不支持的格式。

`verify_expanded_mid_lora_gpu.py --root PRIVATE_PREPARATION_ROOT --authorize-gpu` 只用于另行批准后的隔离 GPU 窗口，还要求该目录下匹配 root 的 `gpu-approval.json` 显式声明 `authorized: true`。它不控制服务、不训练、不部署；加载真实旧／新 adapter 比较零增量 logits，并对256/4K/8K/32K长度执行梯度与显存检查。没有参数或授权文件时，在加载模型前拒绝。此门禁脚本的存在不是已经通过 GPU 验证的证据。

训练包装器要求 `native-mid-lora-capacity-v1` 容量绑定：已测 adapter SHA、完整拓扑与底模身份、精度／checkpoint／offload／QSA／缓存策略、物理 GPU UUID 与硬件属性、完整固定缓存数据 SHA，以及已测最大序列长度。只有 backward 的共享分支检查明确不证明 Adam 容量，旧版仅 `passed:true` 回执不能授权训练。同拓扑后续权重须提供显式、哈希匹配的恢复伴随文件；更换数据或执行策略需重新提供匹配验收。该门禁不保证启动时仍有足够空闲显存。包装器使用训练器同一解析器的最终参数值核对数据授权和游标，显式排除样本不计作已完成更新或无效 loss。

`--fixed-loss-diagnostic-limit 16` 从同一 seed 的训练排列固定选择前16个样本，使用原 prepared／固定 Think cache 的完整 tokens 和 labels，在加载初始 adapter 后、恢复 RNG 前测量 before，在训练更新后测量 after；复用现有 teacher-forced loss，不生成 Think、不改变监督目标。事件记录样本来源／哈希、token-label SHA、有效 token 数、零起点半开监督 label 区间（因果移位排除位置0）及 loss 差值，不输出 token 内容。它是有训练重叠的同例诊断，不是 heldout 泛化、执行成功率或思考质量证明；原 answer-only heldout NLL 保持不变。混合历史教师／已有推理来源须显式使用 `--precomputed-think-manifest`，其 SHA 纳入训练状态恢复绑定。以上均为离线准备能力；准备不授权占用 GPU、训练、停服或重启。

显式批准的单轮训练可用 `run_expanded_mid_lora_training.py` 托管 trainer、每30秒 loss 快照与本轮检查点清理。`mid_lora_checkpoint_retention.py` 只处理该训练目录中已发布事件且 SHA 验证通过的 adapter＋Adam 成对文件，保留最近10份、相对于本轮初始 step 每100次更新的里程碑，以及始终属于最近窗口的最终检查点；不会删除历史目录、未发布文件或 partial，删除意图和完成记录落盘。固定样本评测可选：`--fixed-loss-diagnostic-limit 0 --fixed-loss-interval-seconds 0` 完全跳过基线和同例评测，直接训练；非零 limit 配合 interval 才会定时评测。监控独立持续写入 `monitor-history.jsonl`、`monitor-latest.json`，启动约8小时后写入训练趋势快照 `eight-hour-loss.json`，不触发额外推理、不停止训练；不同样本的 loss 不是同例前后对照。GPU-window plan 的显式 `restore_serving: false` 保留用户要求的不自动恢复推理策略，独立 watchdog 仍负责终止孤立训练进程；`service_already_stopped: true` 只接受 supervisor 明确为 STOPPED 的已释放服务。

严格限定训练来源时，在 `gpu-approval.json` 中设置 `approved_data_sha256`；包装器在创建 trainer 前核对 `--data` 的完整文件 SHA，不符即拒绝。原始目录白名单、文件／行号与来源哈希应另存私有验收记录。`retention_initial_step` 可显式指定里程碑计数起点；未指定时使用本次 `--initial-optimizer-steps`。换数据集要使用独立输出目录、明确的 dataset-transfer 和新数据游标0；保留指定父检查点的权重／Adam，不把旧数据游标直接套到新数据。

`gpu-approval.json` 可显式指定正整数 `retention_keep_recent` 和 `retention_milestone_every`（默认10和100）。只保留最新完整对时，可将里程碑间隔设为超过本轮更新数；历史父断点和独立初始迁移断点不在清理范围。包装器记录 trainer PID 与 `/proc` starttime，避免暂停／监控误认复用的 PID。

混合缓存 manifest 使用 `native-precomputed-think-merge-v1`，绑定合并 prepared/cache SHA，并逐条指向保留的原缓存路径、文件 SHA、物理行号与记录 SHA。加载时验证原记录，原则上只允许重绑 prepared SHA；同一目标存在不同的真实 Think 时，通过原 sample hash 与原记录 SHA 派生显式 variant identity，禁止无依据改名或重写教师身份／token／mask。未提供 manifest 时仍拒绝混合教师。`summarize_mid_lora_loss.py --events EVENTS_JSONL --output PRIVATE_JSON` 输出全局和最近20/100步的样本均值、监督 token 加权均值，并按 source SHA＋监督策略分组；忽略尚未写完的末行，非有限 loss 单独报错计数。这些不同样本的训练统计不能替代固定样本 before/after，也不能混淆 answer-only 与 Think+answer loss。

离线 trainer 默认使用磁盘索引 prepared Sequence／固定 Think Mapping：GPU 加载前逐行验证完整数据、profile、split、原始子集一致性、缓存 digest／来源 manifest；内存只保留行位置和哈希，train／heldout 切片及固定 loss cases 均按需读入，不重写或截断 token／label，不改变 seed、排列、cursor、Adam／RNG。旧 eager API 保留供对照。请求行读取时再次核验文件身份及行 SHA。训练生成 token 完整保存在 `events.jsonl`，常驻 report 仅保留 token hash／数量；heldout 回放 token 仅按显式 heldout limit 保留，limit0 不加载 tokenizer。`--packed-cache-mib` 默认256，必须为正整数，加载后设置 native checkpoint 的 packed expert 缓存上限并写入 receipt；它仅是性能设置，不进入数值 resume 配置，不改变 FP32 累加、rank32 顺序 block8 或监督策略。更大缓存是否更快需要同一完整更新的实际基准证明。

默认解码可用 fresh 完整前向；`--generation-mode native-cache` 只在 tiny 与当前实际前缀通过 fresh/cached logits 和 greedy 一致性门禁后启用。缓存仅存在于一次 no-grad 生成，原生 NGram/GDN/QSA 状态不跨样本或 adapter 版本复用；训练仍是 fresh 全序列。持久训练模式保留冻结下层以支持下一次生成，其显存不能套用释放下层的准备估算。每次 optimizer step 保存独立 adapter，以及同名 `.training.pt` 优化器状态：包含 AdamW 参数组、动量／方差／步数、参数顺序、Torch CPU/CUDA 与 Python/NumPy RNG、下一数据游标、数据 SHA 和训练参数，并绑定 adapter SHA。两份文件持久化后才发布带状态 SHA 的 checkpoint 事件；不要把孤立 adapter 或 `.partial` 当成完整恢复点。CPU 实测保存／恢复后的下一 AdamW 更新与不中断路径逐位一致。仅指定 `--initial-adapter --initial-optimizer-steps --start-sample-index` 是 adapter-only warm-start；额外指定 `--resume-training-state COMPANION` 才恢复优化器和 RNG，当前限单独的 `self_think_sft` arm。恢复前校验 adapter／数据 SHA、底模路径、训练配置、参数顺序、Adam 超参数／张量／步数和数据游标；CUDA RNG 设备数也必须一致，失败不回退到重新初始化。累计 adapter 步数、延续的 Adam 步数和本次新增更新数分开记录，旧检查点不覆盖。这是训练状态恢复能力，不是跨硬件或不同内核的逐位复现承诺。

换训练集但保留已训练 adapter 和 Adam/RNG 时，显式追加 `--transfer-dataset`，并设置新数据 `--start-sample-index 0`；必须配套 `--resume-training-state`。仅允许数据 SHA 改变及新数据游标归零，底模／训练数值配置／优化器校验仍生效。同一数据 SHA、非零迁移游标或缺少状态文件均拒绝；旧 accepted-index 历史不带入新数据集。迁移事件和后续检查点记录新旧数据 SHA 与父状态文件，累计 adapter/Adam 步数延续。后续在新数据上的普通断点恢复不再加迁移标记。CPU smoke 覆盖实际 Adam 状态一致、迁移后下一步逐位一致、非法迁移拒绝及新数据检查点的普通恢复；这不证明换数据后没有遗忘或质量下降。

恢复 Adam 时默认拒绝学习率变化。经明确授权，可配合 `--resume-training-state` 使用 `--override-learning-rate --learning-rate NEW_RATE`；新值必须与旧值不同、有限且位于 `(0, 1e-3]`。该开关仅允许学习率变化，不放宽其他优化器、权重、数据或 RNG 校验；加载原始动量／方差／计数后才设置新学习率，不改写旧检查点。恢复事件和新检查点记录前后学习率。新检查点正常续训时去掉该开关，使用已保存的新学习率；换数据仍须独立指定 `--transfer-dataset`。

`scripts/qwen_exo/pregenerate_mid_lora_think.py --source PREPARED_JSONL --output PRIVATE_DIR --base-profile PROFILE` 使用在线 SGLang 的 `/generate` 串行预生成 Think（并发固定为1，不改服务线程数）。只发送 `generation_plan` 选定的完整因果前缀：schema1 使用 `question_input_ids`，恢复样本 schema2 使用独立的 `generation_input_ids`，不发送目标答案、标签或未来结果。显式复制当前 `/server_info` 的 Think 压制／软收尾配置，通过 `custom_params.qwen_exo_think_shaping` 生效。逐请求前后校验模型指纹、adapter SHA、tokenizer 和配置，核对实际 prompt IDs，保存原始 output IDs 与真实闭合标记，不用解码再编码或补造 `</think>`。进程锁、逐样本原子保存和 manifest 支持断点续跑；`--limit` 可做小批验收，`stop.json` 在请求边界停止。超预算／边界异常保留 review，不进入 accepted 集。输出 `prepared.jsonl`（接受的原样本）、`think-cache.jsonl`（教师、压制策略和 token 哈希）、`train-ready.jsonl`（完整 input_ids/答案-only labels）及 receipt。输出可能包含私有原文或生成内容，不入 Git。

预生成在写任何输出前检查输入与输出文件冲突，包括临时文件、符号链接和已有硬链接；不能把接受子集写回原始 prepared 数据。合法的独立输出目录仍可断点续跑。

训练时使用 `--data PRIVATE_DIR/prepared.jsonl --precomputed-think PRIVATE_DIR/think-cache.jsonl --precomputed-think-source ORIGINAL_PREPARED_JSONL`；会验证接受子集与原样本完全一致及 cache 的完整覆盖。每步直接重放固定 Think，只监督原始答案／动作，不重新采样 Think；评测也使用同一固定 Think，仅生成后续动作，并标记非连续 rollout。改变缓存哈希不能伪装成同一训练断点；换到经过筛选的新数据集需显式迁移，保留 Adam但重设新数据游标。固定教师可能与后续 learner 行为不一致，线上量化与训练 W4A16 也不同；压制是概率偏置，不保证短 Think、正确推理或能力提升。

已有 `reasoning_content` 的 OpenAI rollout 可用 `scripts/qwen_exo/prepare_supplied_mid_lora.py --source INPUT --output PRIVATE_DIR --profile PROFILE` 准备，不调用模型生成 Think。默认只监督答案；显式 `--supervise-reasoning` 则监督当前目标的原有 Think（含闭合边界）和答案／动作，历史上下文仍屏蔽。缺失推理保持空且不监督空 Think 边界，不补造内容。`native-supplied-think-v1` 绑定源文件／推理哈希、`supervision` 和 label 哈希；prepared provenance 必须声明相同策略，修改缓存不能悄悄改变 loss mask。此模式与普通 SGLang 固定 Think 的答案-only策略相互独立，可按数据集接续。改变监督策略应生成新数据视图并显式 dataset-transfer，继承最新权重和 Adam，不能回退到更早检查点；两种 loss 的数值不可直接比较。长训练上下文按既有工具输出隐藏／完整历史单元裁剪处理，原有 Think 和目标不截断。同一数据只选一种格式，避免重复训练；同任务多 rollout 可显式 `--heldout-limit 0`，不得声称独立评测收益。准备文件仅是已有数据的训练编码。

即使训练监督原始 Think，固定 Think 评测仍按原始答案 suffix 和分隔符确定答案起点；`answer_nll` 仅计算答案 token，生成输入保留完整固定 Think，不修改训练 labels。

`prepare_remaining_mid_lora.py --dataset gym|claude --receipt ORIGINAL_RECEIPT --output NEW_PRIVATE_DIR` 按已验证的训练分支排除真正更新过的目标，沿用原任务分组／train-heldout 切分，保留原短样本记录，去重后恢复超长目标。schema2 的完整生成前缀保留历史证据和可读历史 reasoning，不做工具隐藏或历史裁剪；训练侧先仅隐藏 native tool content／`<tool_response>` JSON 根 output/content，保留协议元数据、非工具文字和 assistant 调用；仍超长才移除最早完整历史单元，保护 system、首个任务、最近 user 和最后调用结果单元。目标答案不裁剪，无法容纳的保护核心／完整生成上下文超过模型上限均单独排除。生成前缀和训练前缀分别绑定哈希，训练序列含新 Think／答案后仍不超过32768；旧schema1仍原样可读。恢复样本必须先预生成 Think，直接现场 self-Think 训练会被拒绝，避免误用32K生成预算。Think不是无损记忆，此方案是有损上下文下的动作监督。准备和生成不启动训练或改动正在运行的训练；GPU容量、完整来源和最终mask仍须验收。

长上下文预生成还须扣除 SGLang 的推测解码保留位：按在线参数计算 `max(speculative_eagle_topk × speculative_num_steps, max_speculative_num_draft_tokens)`。只缩小该请求的最大新 Think 预算，完整输入历史不变，调整记录到 `budget-adjustments.jsonl`；否则正好达到模型上限的样本会被总长度校验拒绝。辅助脚本不要命名为 `queue.py`，以免遮蔽 Python 标准库、触发意外重复执行；跨数据集队列和每个捕获进程都须验证唯一所有者。

已验证数据可通过 `scripts/qwen_exo/train_remaining_sequence.py PRIVATE_ROOT` 生成 gym 续训参数；显式 `--authorize-training` 才按配置顺序运行 gym→Claude。每段开始前校验 source/cache 哈希、独立完整前缀验证凭据、最新提交的 adapter/Adam 配对及有限状态，随后以显式 dataset-transfer 从新数据游标0接续，保留累计步数与 Adam。`sequence-status.json` 记录当前真实训练子进程身份和输出目录；监控据此跟随两段训练。运行必须置于原有独立 GPU 窗口/恢复守护之内，中间不重启推理；失败不跳过当前数据继续下一段，结束后恢复启动前的模型。`stop-training.json` 阻止下一段；立即停止仍通过外层已验证 PID 的控制器完成。

`--cache-gate-policy each-prefix` 默认逐实际前缀验证；显式选择 `adapter-revision` 时，只复用绑定底座身份、设备／dtype、adapter Tensor 版本的成功门禁。每个新版本仍先验证一个实际前缀，优化器更新、reset、load、roundtrip 会使门禁失效；失败不能被旧成功结果掩盖。这是代表性前缀验证，不宣称覆盖该版本所有后续前缀，也不消除 QSA 同分选择风险；KV 本身仍不跨生成复用。

生成专家可显式选择 `--generation-expert-backend nvfp4-gemv --fp32-linear-accumulation`，默认仍为 `reference`。这是独立训练参考后端的 no-grad 单 token 路径，不调用 SGLang 服务、不导入其推理运行时，也不使用 Marlin 重量化布局。它借鉴多专家分组执行：直接读取原始 NVFP4 压缩权重，在 GPU 上融合解码与 FP32 GEMV，不物化完整 BF16/FP32 专家矩阵；保留 BF16 解码、SiLU／乘法、down 输出、路由加权和按专家升序累加的舍入边界。流式权重仍需每层一次路由 ID 回传；没有宣称全 GPU 调度。只在当前生成上下文、CUDA BF16 `[1,2560]`、中间维度 640、1–10 个不同专家且原始 NVFP4 权重时启用，多 token prefill、重复专家、其他格式以及梯度路径保持原实现。切换后端会使 cache gate 失效，异常退出恢复上下文；不支持 CUDA Graph。分块 FP32 规约与 cuBLAS 顺序不同，不能宣称逐位等价。独立 GPU 窗口已通过 62 项 codec／生成内核／实际梯度隔离回归。真实 checkpoint 第16/24/31层、每层10个固定专家的交替 A/B 中，热缓存约快6.95–7.44倍，冷上传约快2.10–2.14倍，最大绝对输出误差1.53e-5；这些仅是专家组件结果。第161步完整模型在同一合成问题上两条路径连续24个 greedy token一致。完整模型单次先旧后新的耗时受到预热影响，不作为端到端加速倍数；现有探索性 fresh/cache 数值漂移限制仍保留。GPU测试入口为 `test/registered/qwen_exo/test_native_mid_lora_decode.py`；长上下文/整轮训练质量和吞吐不能由组件数据推断。

CUDA 生成与训练现在共用 cache-aware chunked QSA：全量 `[B,1,N,N]` 与后缀 `[B,1,Q,N]` 使用同一因果选择算术，同分块按较小索引稳定排序。该规则有意替代上游未指定的同分 Top-K 顺序，必须在同一后端上比较训练前后；不能把该参考实现等同线上 W4A4。真实长前缀曾在“训练 chunked QSA／生成 upstream QSA”切换时、尚未使用缓存就出现分歧，因此不能靠放宽 logits 容差跳过验证。GPU native-cache 实验必须提供 `--cpu-validation-receipt` 指向先前隔离 CPU 验证结果；不能在导入 GPU FLA 的进程里重新让 CPU 小模型运行 GPU-only 内核。

`--allow-numeric-drift-research` 仅允许在显式 `experiment + native-cache` 中使用：必须保持完整 prefill hidden/logits 逐位一致、缓存布局/长度/位置正确、张量与 logits 有限、输入未变；随后单 token 解码的逐位置数值差异会原样记录。数值等价失败仍是 `passed=false`，研究接受单独标记，不能包装成缓存正确性、训练重放等价或线上收益。该探索性对照固定底座／普通 SFT／自 Think SFT 的解码策略；自 Think 评测在一次连续生成中跨越真实 `</think>` 产生答案，不在 Think 与动作之间重置缓存。训练依旧独立进行完整 gold replay，答案内容从不进入采样函数。

实验记录答案 NLL、忽略调用 ID 的工具名/参数匹配、格式与重复输出、路由计数，以及同题底座 Think／异题 Think 的条件 NLL 对照。这些不是已执行工具的成功率，也不证明 verbal Think 忠实于内部决策。服务停机必须额外授权；`run_mid_lora_gpu_window.py --plan PRIVATE_PLAN --authorize-stop` 需通过独立 detached launcher 启动，使用退出恢复和独立 watchdog 恢复原 supervisor 服务，不改模型、软件包或服务配置。训练结束不会自动上线 adapter。


### Qwen3.8-Flash-Next NVFP4：隔离单卡路径

`Qwen4ExpForConditionalGeneration` 使用 GDN + QSA、四分支 Gated Residual 和原生 PLE，不能按旧 Qwen3.5 模型直接换目录。官方 NVIDIA checkpoint 是混合精度：主模型 routed experts 为 NVFP4，PLE 为 FP8，MTP experts 为 FP8 分块权重；运行量化名称是 `modelopt_mixed`。

#### Flash-Next RK Loop ×2（实验）

`--qwen4-rk-loop` 默认关闭；原生部署脚本通过 `QWEN_EXO_QWEN4_RK_LOOP=1` 开启。仅支持单卡原生 Flash-Next compressed QSA，以及同一目标检查点的原生 EAGLE/MTP。物理权重仍为48层，第22～25层各执行两次，共52次层执行；原生LoRA和投影权重共享，第二轮使用独立逻辑槽48～51（13组QSA、39组GDN/卷积状态），PLE不重复执行，draft不循环。

每层先计算 `h1=L(x)`、`mid=0.5*x+0.5*h1`、`h2=L(mid)`，再得到 `out=0.5*h1+0.25*mid+0.25*h2`；混合使用FP32计算并按激活dtype落盘。缓存视图必须重新绑定实例方法，不能让第二轮Indexer仍调用第一轮实例。Loop使用独立原生状态命名空间，不能复用关闭Loop时保存的KV/GDN状态。

这是未进行Loop适配训练的推理实验，不保证能力提高。8.33%仅指增加的层执行次数，不是实测延迟或显存增幅；独立缓存、路由变化与MTP接受率都会影响吞吐。相同纯KV预算下，target的12组QSA变为13组，含单层MTP则由13组变为14组；实际容量由启动时GPU/HostKV预算决定。不能把Loop、检查点更新和RoPE变化混在一次对比中，宣称收益来自Loop。

#### SM120 原生 LoRA 分组预填充

`QWEN_EXO_NATIVE_ROUTED_GROUPED_GEMM=1` 显式启用同专家多路由 BF16 Tensor Core 投影；默认关闭，适配 SM120／SM121、routed rank4／8／16及64–1024行。每个16行组至少8条有效路由才进入矩阵路径，稀疏尾组保留原投影。原始NVFP4权重、独立gate/up尺度、完整LoRA、激活和路由归约边界保持；rank8／16仍按独立rank4块顺序累加。基础投影的FP32求和顺序改变，因此不是逐位等价替换。小批decode路径、MTP开关和KV策略不随此开关改变；其他并发／形状仍须单独验收。

8794／SM120／MTP关闭的隔离整模型对照，固定token IDs、冷缓存、各3次正式重复：8K首字中位数从11.585秒降至3.965秒，16K从23.169秒降至7.891秒；回切基线分别为11.580／23.172秒。候选decode约81.8 tokens/s，16项问答与流式／非流式工具输出通过；7组固定续写共141 tokens的top-1一致率为100%，平均NLL增量相对前／后基线分别为0.006075／0.000665。基线观测按哈希保留，部分测量跨受控恢复窗口复用，后基线单独检查漂移。该结果不是256K、任意并发或所有任务质量保证。实际权重组件门禁及图重放入口为 `scripts/qwen_exo/verify_routed_grouped_gemm.py`；上线仍需绑定本机adapter与整模型证据，不因脚本返回成功就自动部署。

另一台8795／SM120保留EAGLE的独立验收：实际adapter的15项组件用例通过；冷缓存8K首字中位数7.776→2.889秒，16K为15.490→5.698秒，回切基线为7.785／15.502秒。16K候选decode为110.93 tokens/s，前／后基线112.05／110.82；固定续写141 tokens的top-1一致率100%，平均NLL差值为−0.011100／−0.000943，未据此宣称质量提升。该机完整前基线在退出同步失败后按哈希保留，只补跑候选和后基线，未混用8794结果。MTP的EXTEND标签可能包含verify／draft工作，GPU记录不能解释为纯prefill耗时；以上首字时间来自未启用profiler的独立测量。


#### 默认部署：已验证的 js4090 参考配置

这是当前验证基线，不是所有硬件／负载都最快的承诺。需要 SM120 PRO6000、兼容 CUDA 环境、完整 Flash-Next NVFP4＋原生 MTP／PLE 文件和足够的主机内存。Host KV 启动准入按实际 cgroup 上限检查；不能按整机空闲 RAM 推断容器可用容量，也不能通过关闭检查强行启动。

| 项目 | 参考启动模板 |
|---|---|
| 容量 | TP=1，context=262144，mem-fraction=0.95，max-running=10 |
| 调度与状态 | prefill=32768，chunk=1024，Mamba 槽=64 |
| KV／PLE | FP8 `fp8_e4m3`，GPU-first Host KV 上限=1300032，磁盘 PLE=`mmap` |
| 执行 | FlashInfer attention／sampling，decode full Graph 默认 batch 1–10（本地候选待验证），prefill eager |
| 模型数值契约 | 已标记的 **MAIN 模型**派生 SM120、Marlin；MTP默认EAGLE 3/1/4、exact RS／threshold=1，可显式关闭 |
| 生成 | output=32768，默认 THINK／保留历史开启，默认及五档思考预算=8192；不强制自动选档 |
| 思考塑形 | suppress=512／strength=5，landing=0.75／bias=8 |
| 功能 | hybrid-prefix／PolicyData 开启；Observer／Score Bias／Capsule／Reflection／Compaction 关闭 |
| 兼容 | 请求解压开启；图像预处理在 CPU，视觉编码仍在 GPU |

```bash
export QWEN_EXO_PYTHON=/path/to/venv/bin/python
PYTHONPATH=python "$QWEN_EXO_PYTHON" scripts/qwen_exo/build_sm120_profile.py \
  --source /path/to/Qwen3.8-Flash-Next-NVFP4 \
  --output /path/to/Qwen3.8-Flash-Next-NVFP4-sm120fast
export QWEN_EXO_MODEL_PATH=/path/to/Qwen3.8-Flash-Next-NVFP4-sm120fast
export QWEN_EXO_DATA_PATH=/path/to/persistent-flashnext-runtime
bash scripts/qwen_exo/launch_native_js4090.sh
```

**必须选择已标记的主模型，而不只是草稿路径。** SM120 会改变 dense／HC 数值与采样契约，标记和模型指纹不能省略；服务启动器在模型目录选择及托管设置之后一次性应用耦合参数。原始全表 scale FP8 PLE 与已有逐行 FP8 PLE 均受支持，但表内容不等价，不能为“对齐配置”擅自转换或复制训练增量。

**已有部署不会被新的 shell 默认值自动迁移。** `service-config.json` 的已保存设置优先于环境默认值，`model-catalog.json` 的选择也可能覆盖 `QWEN_EXO_MODEL_PATH`。通过托管设置与模型选择接口迁移，保留密钥和资料目录，排空请求后由可靠 supervisor／容器重启策略拉起完整启动链。验收实际 `/get_server_info`、`/qwen-exo/status`、配置的 `revision == applied_revision == healthy_revision`、模型的 active/applied/healthy/running 指纹，以及真实 Responses THINK／工具轮；仅看到进程或健康端口不算配置生效。显式环境参数可覆盖普通模板默认值，但不能拆开模型标记绑定的数值契约。

#### 可选：非 SM120 preset 的 CPU 专家换入路径（不是默认）


```bash
export QWEN_EXO_PYTHON=/path/to/venv/bin/python
export QWEN_EXO_MODEL_PATH=/path/to/Qwen3.8-Flash-Next-NVFP4
export QWEN_EXO_DATA_PATH=/path/to/isolated-flashnext-runtime
export QWEN_EXO_TP_SIZE=1
export QWEN_EXO_QUANTIZATION=modelopt_mixed
export QWEN_EXO_KV_CACHE_DTYPE=auto
export QWEN_EXO_SCORE_BIAS_MODE=off
export QWEN_EXO_NATIVE_PLE_DISK_PATH="$QWEN_EXO_MODEL_PATH"
export QWEN_EXO_NATIVE_PLE_BACKEND=pread
export QWEN_EXO_CPU_EXPERT_PAGING=1
export QWEN_EXO_SPECULATIVE_ALGORITHM=
unset QWEN_EXO_ENGRAM_PATH
bash scripts/qwen_exo/launch_native_js4090.sh
```

PLE 从原始 safetensors 按需读行，不把约 51GB 表常驻 CPU/GPU；`pread` 用于 POSIX，`mmap` 是可选后端，不包含未安装的 io_uring 扩展。CPU expert paging 保留模型原生 Top-10 路由和权重，每层仅保留当前专家集；prefill 按实际路由集合分组执行，不能把整批 token 当成只会选同十个专家。启动器选择 `flashinfer_cutlass`、独立 shared experts，并禁用两个阶段的 CUDA graphs。

选择 `QWEN_EXO_NATIVE_PLE_BACKEND=mmap` 时，reader 按 shard 批量收集行与 scale，保持原始顺序和重复行；映射不等于整表常驻。大批量 CUDA 原生逐行 FP8 查询传输原始 FP8 与 FP32 scale，由融合内核执行 FP32 乘法后转 BF16，直接填入已有输出 buffer；小批次、CPU、非连续输出及其他存储格式保留 CPU 解码。回归覆盖有限值逐位一致、带符号零和 NaN 类别。pinned／CUDA staging 在前次异步复制及解码完成后才复用，磁盘读取和准备不进入 graph capture。

QSA 普通 prefill 的地址与累计长度计划只在当前 forward 内共享，各层仍读取自己的 KV；decode graph 保留固定容量 buffer，但仅提取和缩放当前捕获形状（含 dummy rows）。这些优化不改变原生路由、稀疏选择、接受状态或 prefill/decode 调度策略；组件提速不能直接当作端到端加速倍数。

带缓存前缀的普通 QSA prefill 仅在纯 GPU KV pool 中直接将原生稀疏位置映射到 KV bank，在 attention 内读取、转换并缩放选中行，不再物化完整前缀 K/V。`QwenHostFP8KVPool` 只要 `gpu_size < size`（存在主机后缀），就保留每层一次 `get_kv_tokens` 物化完整前缀的基线，再执行 cast/scale 和 dense chunk attention；即使本批选中位置恰好全部在 GPU，也不启用 direct 路径。不从 token 数推断驻留位置，不每层同步读取设备槽位；未经验证的主机分块去重暂存候选不进入此路径。query 长度上界从现有 CPU metadata 每个 forward 计算一次，避免每层读取 GPU 标量。保留 FP8→query dtype→scale→query dtype 的舍入顺序和当前 chunk 写入；无前缀 prefill、decode 和 MTP verify 路径不变。不同 tile/warp 的累加只保证数值容差，不宣称逐位一致。

这是降低临时显存峰值的取舍，不保证所有 chunk 提速：SM120、单请求、全部选中 KV 在 GPU、128K 前缀和 `24/2` 个 Q/KV heads、head dim 256、Top-K 2051 的隔离单层 A/B 中，256-token 增量约 `1.27→0.72ms`、临时峰值 `259.5→3MiB`；1024-token 增量约 `1.79→2.27ms`、`272→12MiB`；4096-token 增量约 `3.98→8.21ms`、`312→48MiB`。基线使用原 GPU-first pool 的 gather/cast/scale 路径，时间为五次交替测量的中位数；服务负载在测量前后采样为空，但 GPU 并非独占。上述不是整模型 TTFT、常驻显存下降或可直接增加 KV 容量的证明，也不代表已部署；主机驻留行仅验证正确性，未测性能。

以上安全边界是本地候选的适用约束，不代表重新部署。线上两个 prefill 文件已回滚；主机分块暂存没有可追溯的基准结果，不能将上述 GPU 单层数据当作它的性能证据。

Host-capable QSA 的选中 KV 路径将槽位清空、逻辑位置映射及 K/V 两次读取合为一个 Triton kernel；不分配选中槽位 scratch，保留原有 BF16 舍入和独立 scale 操作。CUDA 验证覆盖两种 FP8、GPU/主机混合驻留、图重放、因果行与 padding。SM120 上 `2×256` KV 几何、verify width 4、Top-K 2051 的隔离微基准中，batch 1/2 全 GPU 冷读约快 10%，热读耗时约降 40%；50% 主机读取基本持平。这不是端到端吞吐承诺，混入其他请求的测量不计入结论。

已有 PLE 可绑定到独立模型 profile，不必重新下载 NVIDIA 的整张表。磁盘读取支持原始 checkpoint 的 BF16/FP8，以及 `native-ple.json` 声明的 BF16/F16 或逐行 FP8 + FP32 scale。原始 checkpoint FP8 保留 checkpoint 的全表 scale；外部逐行 FP8 先按行 scale 解码为 BF16，原生 PLE 的后续 scale 固定为 1，不能再次乘 NVIDIA 的全表 scale。仅复用表数据，仍加载新模型的原生 PLE key/value 投影，不复用 27B Engram reader。

```bash
python scripts/qwen_exo/build_native_ple_profile.py \
  --source /path/to/original-nvfp4-checkpoint \
  --ple-root /path/to/existing-ple/table \
  --engram-manifest /path/to/existing-ple/engram.json \
  --recovered-mtp /path/to/recovered-mtp.safetensors \
  --combined-source model-fp8-mtp-ple.safetensors \
  --output /path/to/independent-existing-ple-profile
```

构建器校验官方主分片 SHA、MTP 恢复凭据和全部 PLE 源分片，硬链接未修改的主模型/MTP 文件，重建 index，并将 PLE manifest SHA 显式绑定到新 `config.json` 和模型指纹；启动时拒绝源布局/哈希不符。`--source` 须包含 `download-manifest.json` 和 `recovered-mtp-receipt.json`。选择性恢复 MTP 的凭据记录不可变镜像版本、精确 HTTP 206 字节区间和恢复产物 SHA；未下载的 PLE/MTP 合并文件不能宣称通过完整官方 SHA 校验。启动时将 `QWEN_EXO_MODEL_PATH` 与 `QWEN_EXO_NATIVE_PLE_DISK_PATH` 均指向新 profile，使用独立状态目录。

js4090 已实测既有 128 分片、320001536 × 160 的逐行 FP8 表：22 个跨分片、重复及末行查询在 `pread`/`mmap` 的 CPU/CUDA 输出与独立 safetensors 解码完全一致；原生 PLE lookup、异步预取消费和实际 checkpoint key/value 投影也完全一致。该组件 smoke 的 GPU 峰值分配为 144.88 MiB，不是全模型内存指标或端到端生成验收。对原始 BF16 的前 64 行抽查中，既有逐行 FP8/NVIDIA 全表 scale FP8 的 MSE 分别为 `4.20e-8`/`4.41e-8`，不能外推整表精度或 Agent 能力。

原生 Bank 同时保存 KV/GDN、QSA 压缩索引键/坐标，以及 PLE short-conv/ngram 状态；稀疏选择保留完整压缩组和 64-token 对齐。验证阶段只提交接受的 QSA/PLE 状态，普通 GDN 与 ReplaySSM 使用同一接受边界；会话快照显式声明状态组件并拒绝缺项。新模型使用独立指纹和状态目录，不复用旧编译产物或 27B Engram reader。当前路径限制 TP/EP/PP/MoE-DP=1，KV 需 BF16/FP8，不支持旧 NVFP4 KV、dense Score Bias、unified-memory/disaggregation 或通用权重 offload 混用。HiCache、LMCache 与 FlexKV 的 QSA/PLE 主机传输尚未适配，因此明确拒绝启用，不会静默丢失上下文；普通 radix cache 和原生 Bank 不受此限制。

Flash-Next 的知识与反思记忆不再走原生状态编译：文档与反思以文件形式存在知识库中，由服务端记忆工具检索，模型自己决定读哪一段；只有会话初始 GDN 仍使用原生循环状态（含已准入的 `active` 反思）。PolicyData、Cognition、会话压缩及反思来源管理继续使用现有控制面和各自开关，原生 PLE 训练不是启用这些功能的前提。

启用原生 MTP（EAGLE）时，EXO 的 target-only 内部请求使用独立调度，不运行草稿 prefill/verify；外部请求仍保留原生推测解码。Bank 发布和恢复会拒绝缺失、非有限或形状不匹配的 KV/GDN/QSA/PLE 状态，以及重复、乱序或被拆开的压缩组。CPU 回归覆盖完整页导出到稀疏前缀恢复、ReplaySSM、首次热导入和调度切换；这些回归不替代真实 GPU 上的端到端生成验收。

启用反思可设置 `QWEN_EXO_REFLECTION_MEMORY_MODE=active`，会话压缩设置 `QWEN_EXO_RESPONSE_COMPACTION_MODE=active`。Score Bias 保持默认关闭：QSA 尚不支持 dense Score Bias，该限制不等于关闭知识库或反思。已有托管配置可能覆盖启动环境变量，必须核对实际配置；代码更新不会自动改动运行中的服务。

QSA 注意力诊断按真实 top-k 逻辑位置重建概率，未选 token 的概率质量为零，不再用 dense softmax 冒充稀疏注意力。无缓存 prefill 读取本次原始 K；带前缀 prefill 读取缓存 K 并应用实际 scale。它仍是概率重建，不是因果解释；CUDA 端到端诊断及完整 checkpoint 的记忆生成/召回需要在空闲 GPU 上另行验收。

这不是吞吐提升承诺：冷专家换入和高多样性 prefill 会增加 PCIe 传输与布局转换。CPU bank 会校验真实 cgroup 内存限额，不能与占用大量主存的生产模型强行同载。组件回归、按行读表和小型内核验证不等于全量 checkpoint 已生成成功；切换前仍须完成全部权重校验及独立端到端生成验收。

CPU 专家库准入按 `memory.stat` 扣除可回收的干净文件缓存，而非将 `memory.current` 全部视为必须常驻；共享、脏页、写回和锁页不计作可用容量，未触页的专家预留仍累计，并保留 8GiB 余量。PLE 仍使用硬盘 `pread`，不整表加载或锁页。BF16 GEMM 默认分支也须检查实际 GPU：SM120 不启用仅供 SM100/103 的 split-K 内核，不能因分支内导入造成初始化异常。

主模型可容纳于显存时，设置 `QWEN_EXO_CPU_EXPERT_PAGING=0`，并用 `QWEN_EXO_MOE_RUNNER_BACKEND=flashinfer_cutlass` 显式选择 SM120 专家执行后端；`QWEN_EXO_NATIVE_PLE_DISK_PATH` 与 `pread` 保持不变。这仅把主模型专家留在 GPU，不会把 PLE 整表搬入 RAM/GPU。js4090 此组合已完成完整权重加载与启动预热；CPU Top-10 换入路径则曾因长文档编译超过 120 秒而无法完成启动，不能把单层数值一致性当成可用吞吐证明。PLE offload 加载后的清理使用统一 `current_platform.empty_cache()`，其导入必须在完整加载路径可用。

主模型常驻 GPU 时，磁盘 PLE 支持 `QWEN_EXO_CUDA_GRAPH_BACKEND_DECODE=full`，prefill 仍需 `disabled`。每个捕获 shape 分配固定 BF16 PLE 行缓冲；replay 前在图外根据当前 token／请求槽历史按需读行、解码并填充，补齐行清零。Graph 内只读这些缓冲，并由原生 forward 提交 ngram／短卷积或 MTP 候选状态；图外准备不能提前提交。真实 CUDA 回归覆盖 token 变化、请求重排、padding 和 TARGET_VERIFY，检查数值与状态边界；不能删除 NVMe reader 的捕获期 I/O 拒绝来冒充支持。

原生 MTP 使用同一 profile 的 `EAGLE` 路径，可设置 `QWEN_EXO_SPECULATIVE_NUM_STEPS=3`、`QWEN_EXO_SPECULATIVE_EAGLE_TOPK=1`、`QWEN_EXO_SPECULATIVE_NUM_DRAFT_TOKENS=4`。草稿路径指向同一 profile，草稿量化为 `QWEN_EXO_SPECULATIVE_DRAFT_MODEL_QUANTIZATION=modelopt_mixed`，其 block-FP8 专家后端为 `QWEN_EXO_SPECULATIVE_MOE_RUNNER_BACKEND=triton`；主模型仍用 FlashInfer CUTLASS。Qwen4 GR 的推测隐藏缓冲宽度必须取 `hidden_size × hc_count`（当前为 10240），不能错误地按 2560 分配。必须以真实接受长度和请求延迟验证加速，配置存在不是性能证据。

原生 Qwen4 EAGLE 可显式启用 **draft-only BF16 选行 Head 实验**。`--speculative-token-map /path/draft-vocab.json`（启动器环境变量 `QWEN_EXO_SPECULATIVE_TOKEN_MAP`，默认空）为 Qwen4 使用绑定目标 config/tokenizer SHA256 的 JSON，不是通用草稿模型的压缩词表 `.pt`。选中行是草稿独立 BF16 副本，目标 Head 不修改；草稿 logits 仍为完整目标词表宽度，未选行填 `-inf`，不二次映射 token ID。所有 tokenizer special token 与配置的 BOS/EOS 必须保留。要求 TP/PP/attention-DP=1、top-k=1、接受阈值均为 1、无 LoRA／DP LM Head／FP32 Head／softcap；不满足时启动明确失败，不偷偷改变目标精度。

离线准备（仅读 JSON，不加载权重、不使用 GPU、不启动服务）：

```bash
python scripts/qwen_exo/prepare_draft_vocab_map.py \
  --model-path "$MODEL" --tokenizer-path "$TOKENIZER" \
  --token-ids-json /path/reviewed-token-ids.json \
  --output /path/draft-vocab.json
```

输入是已审查的整数 ID 数组；工具去重排序、补齐 special token，并记录来源文件 SHA256；可用 `--source-url`、`--source-revision` 添加来源信息。输出默认禁止覆盖，配置或 tokenizer 变化需重新准备。97,800 行、hidden=2560 的 BF16 副本额外占用 500,736,000 bytes，**不是释放目标 Head 显存**；需给初始化和 Graph 留出空间。启用后在线 disk/distributed/tensor/IPC 权重更新在修改目标前被拒绝；换 checkpoint 要重启并重建选行快照。CPU 回归只验证映射、目标权重不变、全宽输出和启用边界；`test/registered/kernels/test_qwen4_draft_head.py` 与 `test/registered/jit/benchmark/bench_qwen4_draft_head.py` 是独立 GPU 验收入口。尚无该实验的整模型加速保证：须另测接受率、每验证步耗时、实际 tokens/s、Graph/overlap 和目标词表外输出，不能把减少的词表行数当作提速百分比。

SM120 fast profile 的 INT8 目标 Head 也可生成该快照：按块选取 INT8 行及其 BF16 存储的 scale，计算时提升到 FP32 相乘，再转为独立 BF16 草稿行；不改变目标 INT8 权重或 scale，也不生成整张 BF16 目标词表。源权重或 scale 被替换、修改后必须重建，不能继续使用旧快照。

压缩 QSA 的 `draft_extend_cuda_graph=false` 是动态接受长度的能力边界，MTP 草稿 extend 保持 eager；目标 TARGET_VERIFY 和草稿 decode 捕获 full Graph。QSA 不导入未使用的 DeepSeek DSV4/FlashMLA 依赖。MTP LM head 的 `enable_dp_lm_head` 来自运行 `ServerArgs`，不是 `ParallelContext` 字段。

js4090 的真实组合验收：固定空闲单请求、相同原生 prompt、温度 0、强制 128 token，原 eager 总耗时 `10.412s`（TTFT `0.237s`，decode `12.48 token/s`）；full Graph + 原生 MTP 两次为 `1.397s`/`1.209s`（decode `105.52`/`121.86 token/s`）。MTP 草稿接受率 `0.644`/`0.699`，每次验证输出长度 `2.909`/`3.122`；真实日志有 `cuda graph: True`。这是固定短请求的组合收益，不是 Graph/MTP 独立归因，也不是所有任务或 200K 长窗吞吐承诺；混合精度下前后及重复生成非逐 token 一致，不宣称 bit-exact。

此前网关 SSE 中文问答在 `0.82s` 返回正确结果并以 `response.completed` 结束；三个并发请求的算术、排序、12648-token 上下文记号检查均通过。当时运行配置为 `context_length=200000`，实分配 KV 容量 `250560`，`mem_fraction_static=0.93`、Mamba 槽 `64`，decode Graph 捕获 batch 1–5，超过捕获范围走 eager。会话摘要胶囊也已关闭，避免每轮回答后再生成 256-token 隐藏摘要；知识、PolicyData、反思和压缩继续关闭。

带图请求显存紧张时，可设置 `QWEN_EXO_MM_PROCESS_CONFIG='{"image":{"device":"cpu"}}'`：启动器传入原生 `--mm-process-config`，显式图片／视频设备不再被自动 CUDA 选择覆盖。CPU 图片配置同时关闭 nvJPEG GPU 解码；保留同一处理器、原始图片顺序和分辨率策略，不去重、删图或降低清晰度。视觉编码仍在 GPU，需独立留出工作区；js4090 已将托管和启动显存比例从 `0.93` 调为 `0.90`，保留 4K THINK、历史 THINK 和 EAGLE/MTP。完整 1080p PNG／JPEG、四张重复图及两张不同图的真实 SSE 均完成正确颜色回答，验收窗口无新增 CUDA OOM；CPU 单图、重复图和不同尺寸图的像素／网格／token 与参考完全一致。该门禁不代表任意图片数量、尺寸或并发均已验收。

Qwen4 长历史 K/V 可通过 `QWEN_EXO_HOST_KV_CACHE=1` 使用显存优先、pinned 主存溢出的混合布局；`QWEN_EXO_KV_CACHE_DTYPE` 可选 `fp8_e4m3` 或 `nvfp4`。这是KV缓存精度，与模型权重量化独立；NVFP4保存压缩数据及块scale，不是无损压缩，切换须重启并使用按KV精度隔离的运行状态目录。启动时从现有显存预算扣除完整逻辑跨度的QSA索引，再按页分配主模型及启用时的MTP共用GPU槽位前缀；只为剩余槽位分配主存，不保留完整双份镜像。新分配和已释放的槽位优先复用显存；已有主存行不做后台LRU迁回。GPU同时保留QSA索引、GDN／PLE状态和选中工作集，CUDA kernel根据逻辑槽位访问对应存储。预算足够时整个原始KV均可驻留显存；仅统一KV精度不保证不同MTP配置得到相同GPU容量。接受行搬运保留快照式并行赋值，避免跨层级或重叠搬运破坏历史。该路径要求CUDA TP/EP/PP/DP/DCP=1、NHD布局及原生压缩QSA，可用于普通解码或topk=1 EAGLE/MTP；不与通用HiCache、unified-memory、disaggregation或其他FP4配方混用。

Host KV 同时要求 `DCP=1`，未实现的解码上下文并行直接拒绝。原生 Bank 导出在 inverse RoPE 前恢复全局 FP8 K/V scale，还原时把 BF16 激活放到逻辑槽位所在 CUDA 设备后经池 API 写入；缩放各应用一次，不把 pinned CPU 缓冲误当执行设备。Bank 快照协议已升为 `qwen-exo-native-state-bank-v2`，旧版本需重建，不复用旧缩放语义的产物。该源码修复不代表在线服务已部署此版本。

六路 200K profile 保持 `QWEN_EXO_MAX_RUNNING_REQUESTS=6`、`QWEN_EXO_MAX_TOTAL_TOKENS=1300032`、`QWEN_EXO_CUDA_GRAPH_MAX_BS=6`、上下文 `200000`、原生 MTP 和磁盘 PLE。此前 `0.93` 启动预算得到 255616 个 GPU 有效槽位及 1044416 个主存溢出槽位，主模型＋MTP 原始 K/V 分别约 3.17GiB 显存、12.95GiB pinned 主存；dummy page 计入 GPU 字节，QSA 索引、GDN 和工作区另计。此槽位记录不作为当前 `0.90` 配置的容量验收。布局仍是启动预算下的固定分段，不是每次请求按 `nvidia-smi` 空闲量搬运整个会话。

混合方案完成 88 项回归及 11 项 subtests；两轮六路长请求各输入 199744 tokens、生成 128 tokens，并返回各自正确记号。在线混合负载采样到 6 路运行，驻留峰值分别为 845120／904640，未重现此前 1199232 的满驻留峰值，因此不能沿用旧结果宣称混合模式已通过该峰值验收。后续测试按用户要求停止，模型服务继续运行。证据位于 `bench/mixed-kv-20261005/{acceptance,replay-acceptance}.json`。

以下为此前全主存模式的验收记录，不是当前混合布局的峰值证明：

六路实际验收已通过：六个独立 namespace 各输入 199744 tokens，均生成 128 tokens 并返回各自正确记号；采样峰值为 6 路运行、1199232 个驻留 KV tokens，日志对应 `cuda graph: True`。第二轮重复流式请求也通过相同容量与隔离检查。第一次串行灌入每路耗时 28.67–35.72s；之后六路请求总耗时约 174s（五路前缀未命中、重做 prefill），重复流式轮约 92.15–92.55s（部分前缀命中）。这些端到端时间包含冷 prefill、排队和其他长请求对 decode 的影响，不能当作稳态 decode 速度；不保证六个长会话都快速命中。普通网关短问答在该模式下已返回 `response.completed`。实际 Response ID 的两个并行分支及后续查询分别保持 LEFT731／RIGHT842，未串线。证据位于 `bench/six-way-host-kv-20261005/{acceptance,stream-recovery-acceptance,session-branch-acceptance}.json`。

Responses 会话关联优先已验证的 `previous_response_id`／压缩 lineage，其次 `prompt_cache_key`，再用 system／instructions 和首条 user 首行的版本化 SHA256 标签兜底。完整 canonical head SHA256 仍作为区分符，并将模型指纹加入 radix namespace；首行相同或 CRC 相同不能直接共享可写状态。实际 KV 复用仍匹配完整 token 前缀，平行分支各自持有 GDN／PLE 工作槽。标准 Anthropic Messages 没有统一的会话 ID，不从 `metadata.user_id` 猜造，也不改变 SGLang 原有 `session_id` 传输契约。

该 GPU 常驻组合随后通过真实网关 `/v1/responses` 流式生成：中文算术请求正常返回并以 `response.completed` 结束；本机控制台也完成实际聊天。当前试用配置按用户决定关闭外部知识、PolicyData、反思记忆及依赖外部记忆的 Responses 压缩，原始文件保留。关闭 adaptive refresh 时必须同时将 CLI-only 的 `QWEN_EXO_CONTEXT_INTEGRITY_MODE=off`，否则启动校验失败，托管配置可能自动回退；以在线 `applied_revision == healthy_revision == revision` 和实际功能开关确认生效。


#### PRO6000 完整优化 preset：GPU 与启动验证通过，未达 200 token/s

`config.json` 的 `qwen_exo_sm120_fast` 标记将该方案绑定为独立模型，而非进程级 monkeypatch：

| 组件 | 新路径与回退边界 |
|---|---|
| Persistent W4A16 MoE | 复用 NVIDIA ModelOpt→Marlin 的 NVFP4 权重与尺度，1–8 物理行走常驻 tensor-core 队列；大行数保留同 W4A16 精度的普通 Marlin，不保留第二份 CUTLASS 专家权重。 |
| INT8 dense | 原始 BF16 heavy dense 层转 G128 INT8＋BF16 scale；小行数 MMA，prefill／大行数按同一 BF16 反量化权重分块 GEMM。非 BF16 的原生 FP8／NVFP4 层不被误读。 |
| HC 融合 | Down G128、Up G64 的 INT8 HC；层内 attention combine 融入下一次 MLP mix。大行数使用同一反量化权重；跨层仍物化 Tensor，保留 PLE、latent、activation editor 等边界。 |
| FP8 MTP | 保留原生 block-FP8 草稿主体，完整共享目标 INT8 head 模块及尺度；图输出的 proposal 在后续 target forward 前取得独立副本。 |
| 截断 proposal＋exact RS | 草稿按自身温度／top-k／top-p 产生并保留真实完整词表 q；target 按 p/q 与 residual 验证。无静态 hot map，词表仍为 248320。 |
| GDN／Top-K／Sampling | 小行数 gated RMSNorm＋输出投影融合、sorted Top-K≤64；设备端证明 cutoff ties 完整时使用稀疏 verify，否则完整词表回退，不用固定“多留 8 个”冒充严格覆盖。 |

每个串行目标 CUDA Graph 为所有 routed 层复用一份私有 MoE arena，不为每层重复分配；不同 graph／stream 不共享控制计数器。preset 要求 SM120 PRO6000 resident-grid 几何、BF16 激活、TP/EP/PP/DP=1、untied head，不支持通用运行时 LoRA 或 CPU expert paging；启动时绑定的原生完整 LoRA 可使用独立 fast profile。原有 host KV、磁盘 PLE、上下文与并发上限不因 preset 被压到两路。精确 RS 保持的是**该 INT8/W4A16 目标的分布**，不恢复量化前目标。

Marlin 加载按专家在原 packed 存储内重排权重／FP8 scale，不累积整层输出后再 `stack`；不分配仅 FlashInfer 消费的 swizzled scale 副本。PLE 加载结束即释放参数索引，避免闭包循环将已被 INT8 替换的 BF16 参数保留到 GC。HC 的大行数 BF16 回退仍保留，不将其误当作无用副本删除。显式 JSON Graph 配置先归一化，再执行磁盘 PLE／CPU expert paging 的 Graph 兼容性检查。

只创建模型视图，不启动服务：

```bash
PYTHONPATH=python python scripts/qwen_exo/build_sm120_profile.py \
  --source /path/to/native-flash-next-profile \
  --output /path/to/separate-pro6000-fast-profile
```

权重硬链接但不改字节；config 和可编辑 metadata 独立复制。新 config 参与模型指纹，必须重建该模型的 KV/GDN 状态。选择该模型后，`service_launcher` 在托管设置之后默认派生 `--qwen-exo-sm120-fast`、Marlin、原生 EAGLE 3/1/4 与 exact-RS／threshold=1 的耦合参数；`QWEN_EXO_SM120_MTP_ENABLED=0` 保留目标精度并显式关闭MTP。不能只给原模型附加一个 fast flag 来绕过指纹隔离。

原生 LoRA 的 fast profile 继续绑定原训练基座的 config/index SHA 与完整 adapter SHA；只允许独立、经过校验的 SM120 执行标记作为基座 config 比较的例外，不能借此修改模型结构、权重或 adapter。Marlin 仍是 MoE 后端；不能将 fast 理解为换掉 Marlin，也不能把目标 INT8 数值等同于原精度。LoRA 专家的原有 prefill 路径仍可能成为瓶颈，须分别报告冷 prefill、缓存命中首 token 和持续 decode，不能只凭 fast 标记宣称全链路加速。

验证已从离线编译推进到真实 PRO6000：sampling 7 项、INT8 dense 3 项、GDN 94 项、HC 7 项、MoE 8 项及 QSA state 5 项 GPU 检查通过；MoE 重排与原实现逐位一致，覆盖不同 Graph／stream 的私有 scratch。147 组小行数 INT8 MMA／replay 与 FP32 累加 oracle 在原容差内一致；9 组大行数回退保持原 BF16 cuBLAS 行为，不把其 reduction rounding 差异冒充 MMA 错误。Graph 参数校验及 PLE／scale 的最新 CPU 回归另通过 32 项、81 个 subtests，3 项 CUDA-only 跳过。

独立模型实际完成加载、完整 decode Graph 初始化、算术／1–128 序列检查及双请求并发检查。保持 context=262144、max-running=10、host-KV token 上限=1300032、mem-fraction-static=0.95、chunk=1024、EAGLE 3/1/4 和 exact RS；12 个 THINK 长输出样本均生成 4096 tokens，temperature=1、top-p=0.95、top-k=20，未忽略 EOS。客户端首批输出后的 decode 中位数 **95.98 token/s**，范围 **48.07–103.08**；TTFT 中位数 0.204s，accept length 约 2.09–2.52，整个验收进程峰值显存 92249 MiB。**未达到 200 token/s，也未完成广泛质量回归或同输入旧版本 A/B，不能声明整体提速。** 证据位于 js4090 的 `/root/autodl-tmp/pro6000-port-20261021/runtime-acceptance/`；模型视图仍与原模型指纹、KV/GDN 状态隔离。

实验启动入口随后切到同一优化源码／独立模型，Supervisor `qwen` 在 30000 启动并达到 ready，未恢复旧模型；10 个同时发起的原生算术请求全部正确。带临时密钥的 `/v1/models` 与 Responses SSE 已贯通，后者以 `response.completed` 结束，delta 与终态文本一致、末个数值为正确结果，但未遵守“只输出数字”的严格格式，因此该格式 smoke 仍记录失败，不能称全部质量门禁通过；临时密钥已撤销。

实验 launcher 必须继承原入口的 `SGLANG_ENABLE_REQUEST_DECOMPRESSION=1`；遗漏后，PI／网关发送的压缩 JSON 会被错误地直接解析，返回 HTTP 400 `There was an error parsing the body`。已恢复该开关，并使用本机 PI 的既有 `qwen-local` 公网配置验证成功，未修改客户端密钥或要求关闭压缩。

同轮还纠正了实验入口绕过 `service_launcher` 的功能回归：最终重新使用完整 `launch_native_js4090.sh → launch_js4090.sh → service_launcher`，继承原始托管设置、人格／知识目录与 API key store，独立模型只隔离 KV/GDN 状态。运行时 `reasoning_parser=qwen3`、`tool_call_parser=qwen3_coder`；本机 PI 经原公网配置以 xhigh 完成两轮 THINK、一次真实 read 工具调用，正文无 THINK／tool-call 控制标签。未用关闭 QWEN-EXO 功能换速度。

随后选择性加入不重新量化的执行优化：INT8 dense 使用精确整数转换和 BF16 成对乘法，仍在 MMA 前按 BF16 舍入；GDN 的 QKVZ／BA 已量化权重与尺度一次合并为共享存储，小行数合并 GEMM 并启用已有 ratio-3 splitter；HC 必须物化的 combine 边界改成单 kernel，保持 FP32 分步乘加再转 BF16；PLE 的 ≤128 行 mmap gather 改为直接按行拷贝，prefill 继续向量化。保留现有 NVFP4/W4A16 persistent MoE、FP8 MTP、完整目标词表与 exact RS；未照搬静态 draft 热词表、shared-expert 融合的不同舍入算法或跨 PLE／EXO 边界融合。

最新验证：128 项 GPU 检查和 11 个 subtests 通过；CPU dense/worker 检查 19 项和 73 个 subtests 通过；PLE 检查 17 项和 100 个 subtests 通过，3 项 CUDA-only 跳过。dense 新旧内核在 12 组形状及 3328 组 signed-byte／scale 边界组合中数值一致；完整 LM head 交错计时基本持平，其余部分形状降低耗时。真实模型最终十请求并发算术全部正确。

保留完整 EXO 功能的同模型 A/B（相同 prompt、THINK、temperature=1、top-p=0.95、top-k=20、每次 2048 tokens，预热后各三次）：baseline decode 中位数 107.02 token/s，候选 105.34 token/s；按 accept length 归一化的步骤率估算分别为 44.33／45.49 steps/s。**组件优化未证明稳定的端到端吞吐提升，200 token/s 仍未达到**。相同 32 道固定抽样 GSM8K、temperature=0、关闭 THINK、双并发检查：baseline 30/32，最终候选 31/32；这只是不退化的有限样本证据，不是全量质量保证，也不是对原始 BF16／W4A4 模型的比较。证据：`/root/autodl-tmp/nvfp4-speed-20261021/`。

PLE 内存／I/O 实测：容器 cgroup 上限 120 GiB、soft limit 118 GiB；当前 FP8＋row-scale 表约 48.88 GiB，展开 BF16 为 95.37 GiB，不能以宿主机空闲内存推断可安全整表 pinned。两次 2048-token decode 分别读取约 803／376 MiB、发生 2356／1324 次 major fault，但 cgroup I/O pressure 只有约 54／23 ms，内存 pressure 约 145／55 ms；磁盘确有参与，但这些样本不支持“磁盘等待是速度减半的主因”。CPU warm 32／128 行 gather 从约 263／783 μs 降至候选算法约 31／116 μs，排除了 GPU 索引同步与 H2D，不代表完整 PLE 延迟。未启用整表 BF16 pinned，也未更改 PLE 权重。

#### 四项执行优化候选：已实现与验证，未通过吞吐上线门禁

在保留同一权重、INT8 舍入、完整目标词表与 exact RS 的条件下实现了四项扩展：PLE 图输入准备拆成 start/finish，让 CPU 查表与 replay metadata 准备重叠，并复用有界 pinned 索引缓冲；草稿 q 直接写入最终 `[B, steps, V]` 切片，保留 replay 后独立快照与所有 padding 步清零；将 INT8 shared expert 加入原 NVFP4 persistent MoE 队列；在非 PLE、非 EXO 干预和非中间隐藏状态观察的边界，连接本层 MLP combine 与下一层 attention mix。跨层 HC 使用独立严格算术 specialization，原层内融合不被改写；MTP 最终隐藏状态仍完整物化。

最终候选联合回归 **120 项和 373 个 subtests 全部通过**，覆盖 CUDA 数值、q/RNG、padding→full→padding、跨 Graph／stream、反序 pending gather、状态提交与原生大行数回退。候选实际 PI xhigh 完成 THINK 与 read 工具调用，正文无控制标签；十路原生算术均正确。实际 trace 出现 shared persistent kernel 与严格跨层 HC kernel，非仅接线。

合成 hot-cache shared-expert 组件测试在 M=4 时，unique routing 约 92.88→84.05 μs、重复 routing 约 26.12→19.19 μs，不能当作整模型加速。完整 EXO 配置不变、官方模板原生生成、temperature=1/top-p=.95/top-k=20、2048 tokens、一次预热后三次的 A/B：原版中位数 **112.86 token/s**；I/O 工作线程执行 CUDA event 同步的首版仅 **58.17**；同步回 producer thread 后一版 **106.47**；去掉额外 event 往返的 pinned-copy 候选 **93.85**。恢复原版后重测为 **93.76**，说明存在明显时序／采样波动，不能把前后全部差异归因给代码。所有候选均未证明稳定整体收益，故**运行入口恢复原完整 EXO 版本，不默认部署这四项扩展**。固定同样 32 道 GSM8K，原版 30/32、最终候选 31/32，仅是有限质量证据；未声明模型能力提升或 200 token/s。实现保留在 `/root/autodl-tmp/nvfp4-four-20261021/`，测试和回退证据在其 `evidence/` 下；最终运行源码仍为 `/root/autodl-tmp/nvfp4-speed-20261021/candidate`。

### Apple Silicon

macOS 不需要 Docker，也不需要 CUDA，走原生 MLX：

```bash
bash scripts/qwen_exo/install_mlx.sh
export QWEN_EXO_MODEL_PATH=/path/to/Qwen3.8-27B
export QWEN_EXO_DATA_PATH=/path/to/qwen-exo-runtime
bash scripts/qwen_exo/launch_mlx.sh
```

## 控制台

控制台默认只监听 `127.0.0.1`，不要直接暴露到公网。本地建隧道：

```bash
ssh -N -L 30000:127.0.0.1:30000 <gpu-user>@<gpu-host>
```

然后打开 `http://127.0.0.1:30000/qwen-exo/`。

| 入口 | 用途 |
|---|---|
| `/qwen-exo/`（`#/overview`） | 总览与运行状态 |
| `#/chat` | 对话 |
| `#/trace` | 召回轨迹：逐请求的记忆工具调用 |
| `#/attention-diagnostic` | 对话注意力诊断 |
| `#/server-sessions` | 服务器会话管理与删除 |
| `#/knowledge` | 知识库、人格（PolicyData/Cognition） |
| `#/reflection` | 反思记忆与夜间整理运行记录 |
| `#/editor` | 轨迹微调（实验，需启用） |
| `#/catalog` · `#/api-keys` · `#/settings` | 模型目录 · API 密钥 · 托管设置 |

API 密钥页可在签发时选择或对已有密钥修改**记忆模式**，新密钥默认共享，已有密钥保持原类型：

| 模式 | 可读取的记忆 | 新写入及修改的位置 |
|---|---|---|
| 共享 | 共享空间 | 共享空间 |
| 私有＋共享（`private`） | 共享空间＋该密钥自己的私有空间 | 仅该密钥的私有空间 |
| 仅私有（`private_only`） | 仅该密钥自己的私有空间 | 仅该密钥的私有空间 |
| 超级读取（`super`） | 共享空间＋所有 KEY 的私有空间，包括已吊销／删除 KEY 保留的文件 | 仅该密钥自己的私有空间 |

私有空间按稳定的密钥 ID 隔离，普通密钥无法读取其他所有者的文件；只有显式授予超级读取的 KEY 可跨所有者读取。模型不能通过工具参数或请求字段提升权限。私有文件位于运行状态目录的 `private-memory/<key_id>/knowledge/`，不在共享知识目录中，因此共享索引、夜间整理和全局初始 GDN 不会吸收私有内容。自己的私有结果用 `private/...` 路径读取，超级读取访问其他所有者时用 `private-keys/<key_id>/...`。仅私有模式拒绝没有 `private/` 前缀的共享读取，并排除共享自动提示与由共享记忆生成的初始 GDN、latent／activation editor；统一配置的人格指令不属于普通知识记忆，保持原行为。

切换模式对后续请求生效，不更换令牌、不迁移或删除原私有数据；进行中的请求保留接收时的权限。原始私有文件仍归同一个 KEY 所有。响应、压缩续接、会话缓存同时绑定 KEY 与模式，切换类型后不能通过旧 `previous_response_id` 读取先前更高权限的结果，必要时开启新会话。超级读取只增加文件读取权限，不允许修改／删除别人的记忆，也不授予 KEY 管理或其他会话访问权。本地管理控制台仍是可信管理员界面，不应暴露到公网。

知识库目录树将各 KEY 的私有空间列为顶层入口，与共享目录并列。入口使用简短名称并单行省略，悬停查看完整 KEY、模式及失效状态。管理员可查看和管理工作笔记、反思文件、手动总结及回收站；KEY 切回共享、吊销或删除后，保留的记忆仍可管理。

网页内可拖动文件或文件夹到其他目录／KEY／共享空间，也可用“移动到…”菜单选择目标空间与文件夹。失效 KEY 的空间菜单提供“迁移记忆”，将该空间全部知识文件移入一个新命名文件夹，运行状态、回收站和会话记录不迁移。移动后文件归属与读取权限跟随目标空间，KEY 本身的读取模式不变。私有移入共享需要额外确认，所有具有共享读取权限的 KEY 随后都能访问；移入私有无法撤回旧会话已经读取的内容。

迁移保留文件字节、空目录和当前总结，不覆盖同名目标，也不合并已有目录。当前仅支持同一文件系统内的原子迁移，跨文件系统请求会被拒绝并保留源数据。中断或并发修改导致恢复冲突时返回 409，数据保留在源／目标路径及恢复记录中；用相同的源与目标重试恢复，不要删除恢复记录或直接覆盖文件。迁移会撤销新请求的旧记忆提示及受影响的初始记忆状态，已交付给旧会话的文本和 KV 不可追溯清除。

管理员 API `GET /qwen-exo/knowledge/memory-spaces` 列出私有空间；知识库文件接口可用 `memory_key_id=<KEY ID>` 显式选择空间，省略时仍是共享空间。这个参数只适用于可信的本地管理接口，不能用来改变公网推理请求的所有者。

`POST /qwen-exo/knowledge/transfer` 接受 `{source_key_id,destination_key_id,source,destination,confirm_publish}`。KEY 为 `null` 表示共享空间；路径分别相对于各自的知识根目录，`destination` 是完整目标路径。空 `source` 仅允许迁移整个私有空间到非空的新目录；私有到共享必须显式设置 `confirm_publish=true`。该接口仅供可信本地管理员使用，不授予推理 KEY 跨空间写入权限。

管理 API：`POST /qwen-exo/api-keys` 接受 `{"label":"名称","memory_scope":"shared"}`（省略默认共享）；`PATCH /qwen-exo/api-keys/{key_id}` 接受 `{"memory_scope":"private_only"}`。可选值为 `shared`、`private`、`private_only`、`super`，列表返回每个密钥的类型，修改不需要重启模型。

公网代理必须保留每次请求的真实 KEY，交由后端动态密钥表鉴权，不能将 `Authorization` 改写为固定令牌，也不能只允许一个旧 KEY。兼容 `X-API-Key` 客户端时，只在没有 `Authorization` 时将其转成 Bearer；缺失或无效 KEY 应返回 401。否则不同调用者会被归为同一个记忆所有者。

## API

OpenAI 兼容。

```bash
curl --no-buffer http://127.0.0.1:30000/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "duckgpt",
    "input": "解释当前服务的混合注意力状态如何恢复。",
    "stream": true,
    "max_output_tokens": 256
  }'
```

```bash
curl 'http://127.0.0.1:30000/qwen-exo/knowledge/tree'                 # 刷新索引，返回目录与统计，不含全量文件行
curl 'http://127.0.0.1:30000/qwen-exo/knowledge/files?area=imported&limit=100&offset=100' # 第二页文件元数据
curl 'http://127.0.0.1:30000/qwen-exo/knowledge/search?q=deploy'      # 与模型同一套词面检索
curl 'http://127.0.0.1:30000/qwen-exo/memory-tool-calls?limit=10'     # 最近的记忆工具调用
curl 'http://127.0.0.1:30000/qwen-exo/request-traces?limit=10'         # 请求索引
curl 'http://127.0.0.1:30000/qwen-exo/telemetry?limit=100'             # 遥测
curl 'http://127.0.0.1:30000/qwen-exo/memory/dream'                    # 夜间整理状态
```

知识库文件列表使用服务端分页，控制台每页 100 行。`/knowledge/files` 支持 `folder`（空串为根目录）、`nested`、`q`、`area=all|imported|work`、`limit=1..200` 和非负 `offset`，返回 `files/total/total_bytes/offset/limit`。翻页只读取 SQLite 元数据，不重新扫描文件系统或返回正文；总数与文件行来自同一读事务。目录和 `work-memory/` 归属按大小写及路径边界精确匹配；名称、标题和总结标题筛选采用 Unicode 大小写折叠的字面子串，`%`、`_` 不作为通配符，查询最多 256 字符。目录统计包括空目录及已索引隐藏目录。后台总结／整理继续使用完整 `metadata()`，不受页面上限影响。

页面在筛选、目录或区域切换时回到第一页，忽略已过期请求；加载失败后仍可修改筛选或重试。重命名／移动后刷新当前目录，删除末页最后一项时自动回到有效页。该 API 形状与前端资源需要配套更新；代码提交不代表线上部署或重启。

## 本地验证

不加载线上模型：

```bash
PYTHONPATH=python python -m pytest test/registered/qwen_exo -q
```

构建控制台：

```bash
cd frontend/qwen-exo && npm ci && npm run build
```

GPU 预检：

```bash
python3 scripts/qwen_exo/check_cuda.py
python3 scripts/qwen_exo/check_imports.py
python3 scripts/qwen_exo/check_kernels.py
python3 scripts/qwen_exo/smoke_contracts.py
```

## 目录

```text
python/qwen_exo_booster/             运行时、记忆工具与索引、反思、Observer、API
python/sglang/                       推理引擎与 scheduler 集成
scripts/qwen_exo/                    构建、启动、预检、smoke 与评测工具
scripts/qwen_exo/corpus/knowledge/   事实知识与反思知识源
scripts/qwen_exo/corpus/policydata/  版本化 PolicyData 源文件
scripts/qwen_exo/corpus/cognition/   可选 Cognition 源文件
docker/                              Dockerfile 与部署配置
frontend/qwen-exo/                   React / Vite 中文控制台
test/registered/qwen_exo/            回归测试
```

## 许可

Apache-2.0。基于 SGLang 二次开发。
