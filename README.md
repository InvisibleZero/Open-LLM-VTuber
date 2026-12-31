# 本地实时语音数字人（Local Live VTuber）

**基于 [Open-LLM-VTuber](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber) 的二次开发**：保留上游的实时语音对话骨架，补齐**本地语音合成接入、可视化控制台、训练闭环、直播弹幕接入**，并围绕「改完能不能自动判好坏」补了一套**观测埋点、RAG 检索、提示词分层、工具调用治理与业务评估计算**。

`Python 3.10+` · `MIT`

---

## 项目简介

- **这是什么**：完全跑在本地的实时语音数字人：用户语音 → 语音识别 → 大模型生成 → 本地语音合成 → Live2D 形象驱动；外加一条从真人语料到上线模型的训练闭环。
- **项目内容**：六块：① **语音接入**（IndexTTS-2 合成器 + 切句器首音优化）② **控制台**（独立进程，45 个服务模块 + 单页前端）③ **训练闭环**（语料 → 教师代答 → 清洗 → 微调 → 合并 → 量化 → 注册）④ **观测与评估**（统一埋点 + 业务判据库 + 纯评估计算器）⑤ **检索与记忆**（章级注入 RAG + 按用户隔离的长期记忆）⑥ **工具调用治理**（六道闸 + 旁路抽词 + 垫话池）。
- **验证方式**：离线测试与真实模型评估分开。历史数据仅作参考，不代表当前版本已通过验收。
- **边界**：上游提供骨架与基础链路，**本项目做的是增量改造**（详见下节）；「流式首音」仍在实现中、**打断挂起**，没有真实开播数据。
- **阅读路线**：本 README：本节 → [边界声明](#一边界声明) → [可量化指标](#四可量化指标带口径) · 想看代码：[目录地图](#三目录地图)
- **演进记录**：[HISTORY.md](./HISTORY.md)（项目从 0 到 1 的过程）
- **核心取舍**：[DECISIONS.md](./DECISIONS.md)（16 条技术取舍：问题 → 候选 → 选择 → 代价）

---

## 一、边界声明

### 上游自带（基础能力）

- Agent 架构与会话历史窗口（按用户检索的长期记忆为自研）
- MCP 工具接入层（客户端、注册、适配、执行；工具调用前的治理闸门为自研）
- 语音识别与语音合成的框架层与工厂模式（IndexTTS 合成器接入为自研）
- WebSocket 通信与前端 Live2D 渲染
- 配置管理与热加载的基础结构

### 本项目新增 / 改造

| 模块 | 内容 | 规模 |
|---|---|---|
| 语音合成接入 | 接入 IndexTTS-2：新增合成器 + 5 处适配（合成器工厂、配置定义、单轮对话、语音预处理、连接处理） | 新增 1 个模块 + 5 处改造 |
| 切句与首音 | 切句器加冒号切点、语气词「了」软切、14 字兜底；首音估算峰值 4.21 秒 → 2.55 秒 | 1 个模块 |
| 控制台 | 独立进程的可视化控制台，覆盖概览 / 训练 / 角色 / 语音 / 直播 / 日志六个页签 | 后端 45 个服务模块 + 自研前端 `panel.html` |
| 观测与埋点 | `panel_events.py` 写入器 + 路由统一接入（40+ 接口）；trace id 串三进程；异步批量写；固定测试集 20 条 + 契约集 14 条 | 1 个写入器 + 2 处路由接入 + 跑测脚本 |
| RAG 与记忆 | `rag/` 检索、重排、闸门、预算、索引版本；章级注入；按「渠道:编号」隔离的多用户长期记忆 | 9 个模块，2,261 行 |
| Prompt 分层与出包 | `prompt_stack/layers.yaml` 9 层（预算 / 冲突优先级 / 裁剪顺序）；出包、激活、回滚 | 9 层配置 + 出包脚本 |
| 工具调用治理 | 六道闸（参数校验 / 超时 / 缓存 / 摘要 / 意图闸 / 降级垫话）、1.7B 小模型抽词与改写、垫话池 6 句共 8.37 秒 | `mcpp/` 4 个模块 + 工具测试 68 项 |
| 评估诊断 | 逐题评分、采集与诊断数值提取 | `evaluators/`、`scripts/eval_answer_score.py`、`scripts/eval_collect.py`、`scripts/eval_ca.py` |
| 训练闭环 | 独立工程 `LLM-Train`：语料抽取 → 教师代答 → 清洗 → 微调 → 合并 → 量化 → 模型注册 | 独立工程（不在本仓库） |

### 前端说明

| 界面 | 位置 | 来源 |
|---|---|---|
| 对话前端（Live2D、字幕、聊天） | `frontend/`（git 子模块） | 上游 [Open-LLM-VTuber-Web](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber-Web)，锁定 `build` 分支 |
| 控制台前端（配置 / 训练 / 角色 / 语音 / 直播 / 日志） | `panel.html` | 本项目自研 |

```bash
git clone --recursive https://github.com/InvisibleZero/Open-LLM-VTuber.git
# 已克隆过可补：git submodule update --init --recursive
```

### 尚未完成（如实标注）

- **打断挂起**：当前只做流式范围内的首音、切句与静音位置，不支持实时打断。
- **无真实开播数据**：评估数据来自离线固定测试集与弹幕桥模拟输入，尚未做真实直播长跑。
- **游戏执行线**：已挂起，保留代码。

---

## 二、架构

```
用户语音
  ↓ 语音活动检测 → 语音识别
  ↓
弹幕桥（B 站弹幕 → 四档优先级队列 → 主服务）        ← 直播入口
  ↓
对话核心（单 Agent + 会话历史 + 按用户检索的长期记忆）
  ├─ 提示词组装（9 层：硬约束 / 人设 / 企划 / 风格 / 话题 /
  │              记忆 / 世界观 / 历史 / 输入；每层带预算、冲突优先级、裁剪顺序）
  ├─ 检索（知识库 + 用户记忆共用一套索引；章级注入）
  ├─ 工具调用（意图闸 → 旁路小模型抽词 → 百科查询 → 垫话 / 降级）
  ├─ 大模型（本地推理服务）
  └─ 输出闸（人设与安全约束兜底）
  ↓
切句（按标点与软切点分句） → 语音合成（本地引擎，音色可切换、可融合） → Live2D

旁路：全链路埋点（trace id 串三进程）→ 业务判据与评估计算（显式输入，不自动运行完整 Eval）
```

**控制台是独立进程**：通过 HTTP 与主服务通信；主服务的模型、人设、音色启动时加载、不热重载，改完配置由用户主动触发重启，改界面代码不用碰主服务。

---

## 三、目录地图

| 路径 | 说明 |
|---|---|
| `src/open_llm_vtuber/` | 后端主服务（上游骨架 + 本项目改造） |
| `src/open_llm_vtuber/console/services/` | 控制台后端 45 个服务模块 |
| `src/open_llm_vtuber/mcpp/` | 工具治理：`tool_gate.py`、`tool_guard.py`、`tool_small_llm.py`、`tool_filler.py` |
| `src/open_llm_vtuber/tts/` | 语音合成（含 `index_tts.py` 接入） |
| `src/open_llm_vtuber/utils/sentence_divider.py` | 切句器（冒号 / 语气词软切 / 14 字兜底） |
| `panel.py` / `panel.html` / `panel_events.py` | 控制台入口与前端、统一埋点写入器 |
| `evaluators/` | 评估判据库（纯函数、阈值不入库） |
| `rag/` | 检索、重排、闸门、预算、索引版本、记忆 |
| `prompt_stack/` | 提示词 9 层配置与拼装 |
| `scripts/` | 跑测、业务评估计算器、出包、弹幕桥、知识库构建等脚本 |
| `tests/` | 测试（含固定评估集数据与 fixture） |
| `frontend/` | 上游对话前端（git 子模块） |
| `tools/`、`games/`、`game_kb/` | 游戏执行子系统（挂起，保留代码） |

---

## 四、可量化指标（带口径）

| 指标 | 数值 | 采集方式与口径 |
|---|---|---|
| 历史测试（旧体系） | **1,905 passed / 2 skipped / 46.28 秒**（2026-12-28 本机项目 venv 非 live 全套离线测试） | `python -m pytest tests/ -q`，无需模型与私有数据 |
| 评估诊断 | 逐题评分、采集与诊断数值提取 | `evaluators/`、`scripts/eval_answer_score.py`、`scripts/eval_collect.py`、`scripts/eval_ca.py` |
| 首音（估算） | 峰值 2.55 秒、P90 2.55 秒（基线 2.31 秒，12-18） | 首段字数代入公式，**不调用 TTS**，不是实测 |
| 首音（端到端实测） | 5.8 秒（12-01） | 模拟观众喂一条，测「到达 → 首音」；瓶颈在合成队列排空。与上一行**不是同一口径** |
| 一致性跑测 | 20 条串行中位 255ms（模型段 195ms）；冷启动 7,044ms | `scripts/run_bench.py`，固定 20 条、每轮清上下文；HTTP 往返≠首音 |
| 并发压测（5 路） | 20/20，中位 1,595ms（串行 6.2 倍），最长 3,349ms | 同脚本 `--concurrent 5`；不进历史对比 |
| RAG 召回 | recall@3 80%（重排实验曾到 90%，口径待统一） | 25 条评估集（20 真问 + 5 负样本）；章级注入后使用率见上 |
| 规则判「要不要回」 | 97.5%（回测集）vs 同题 14B 模型 52% | 评估集 100 条 + 留出集 51 条 |
| 工具治理 | 旁路预抽每条省 2,035ms；工具测试 68 项；垫话池 6 句 8.37 秒 | 同一问题两条路径对照 |
| 训练耗时（1,278 条 × 2 轮） | 约 15 分钟，峰值显存 12.3G | 独立训练工程实测 |

> 口径说明：没有实测的数字不写估值；两套首音口径不混用。

---

## 五、30 秒验证与运行

```bash
# 1) 克隆（含上游对话前端子模块）
git clone --recursive https://github.com/InvisibleZero/Open-LLM-VTuber.git
cd Open-LLM-VTuber

# 2) 装依赖（Python 3.10+；任选一种）
uv sync
# 或：python -m venv .venv && .venv/Scripts/activate && pip install -r requirements.txt

# 3) 跑测试 —— 不需要模型/私有数据，本机实测 1905 passed, 2 skipped in 46.28s
python -m pytest tests/ -q
```

以下命令需要本地模型 / 服务就绪（仓库**不含**模型权重、角色人设、音色、私有数据与评估包）：

```bash
python run_server.py                  # 对话主服务
python panel.py                       # 控制台（独立进程，HTTP 与主服务通信）
python scripts/run_bench.py           # 一致性跑测（20 条固定集）
```

项目研发引导已接入 ChangeAcceptance（CA），见 `AGENTS.md`。项目地图、历史和基线存放在本地，不随 Git 克隆。使用受信 CA 的 `start` 查看全部一级职责和当前环境，`map` 深入定位。本仓库不提供旧本地验收入口，也不得运行或迁移旧数值基线。离线单测不需要模型与私有数据；真实或完整 Eval 必须另行授权。

首次运行需参照 `config_templates/` 创建自己的 `conf.yaml`，并准备 Ollama 模型与 IndexTTS-2 服务（默认 HTTP 9880）。

### CA 验收与测量

旧评价体系与旧 B1 已归档，不作为新版研发参照。CA 导览和地图保留，本机已安装测量与比较入口，本机新版 B1、P1 已建立，其他克隆须独立核实，不从历史脚本或旧报告重建登记。业务测量和报告由项目负责，政策、版本、存证及采用决定由 CA 管理。

- 六组取数：`scripts/eval_collect.py`。冻结包选择和同源校验：`scripts/eval_ca_adapter.py`。取数可能调用真实模型，须另行授权。
- `scripts/eval_ca.py` 只转换给定样本的诊断字段，不定义正式指标、阈值或升版建议。`scripts/eval_reports.py` 写入每次独立的脱敏报告。专项脚本的判分及历史实验数字不能代替统一验收。

- 本机 `.change-acceptance/eval/eval.py` 导出 `from scripts.eval_ca_functions import compare, measure`，同目录 `runtime.json` 为 `{"adapter":"ca.functions/v1","timeout_seconds":1500,"report_roots":["logs/probe/ca"]}`。本机文件不随克隆；不得覆盖现有配置。不能把发现入口视为运行许可。
- 评分采用当前研发 AI，用户辅助校准，不配置本地初评。获准执行前在本机 `.change-acceptance/eval/current_ai.json` 填写 `judge_identity`、`short_persona`、`wait_seconds`。身份必须是实际判分模型与版本，上下文沿用既有角色，不在此修改人设。配置不代表授权，也不自动设置登记、政策或基线。
- 正常候选验收仍从 CA `accept evaluate` 发起。宿主需保留这一调用，同时允许当前 AI 读取本机 `.change-acceptance/eval/active_request.json`，定位本轮 `scoring.json`。原调用内只采集一次；AI 读取盲评材料后，以原 `request_id`、`judge_identity` 提交 `ratings` 和 `safety` 回执到同目录 `submitted.json`。回执字段见 `scripts/eval_measure.py`；只使用中文失败分类，不复制私人正文。先写临时文件，再原子改名，避免评分进程读到半文件。CA 原调用接着执行比较、政策判定、存证与用户决定，项目不新增版本或验收管理。
- 等待时限包含采集与评分等待，`wait_seconds` 须在 1～1200 秒内，且给 CA 的 1500 秒总预算留出比较与存证时间。实际宿主若无法保持调用并同时评分，应明确停止并保留材料，不切换独立裁判或偷偷延长预算。本轮只验证了本机后台调用，不宣称所有 MCP 客户端已验证。
- 超时或进程中止后保留原请求。发现 `current_ai.lock` 或 `active_request.json` 必须先核对任务及 CA 历史，不抢锁、不自动重新采集、不把上一轮结果用于新验收。`scripts.eval_session finish` 可整理原测量，但不会补完已中止的 CA 验收。手动首测也可显式授权后运行 `scripts.eval_session prepare` 和 `finish`，结果走 CA 的可信首测导入；普通候选优先使用原 CA 调用内的评分衔接。
- 盲评材料包含私有回答，仅按用户批准的数据边界给当前研发 AI 使用，不对外公开。题集、规则、冻结包、材料和评分配置变化均阻断续接。
- 当前候选口径：M1–M4，G1/G2 普通问题按各组适用次数 ≤5%，严重事件零容忍；G3 只认必要结构。G4 要求有效回应 ≥70%、人格一致 ≥85%、知识检索 ≥55%、互动决策 ≥85%，按原始总值逐项判断，不对组成因子另设门槛。M5 无真实首音时不登记。原始诊断仅在项目本地，CA 只收 `logs/probe/ca` 下的脱敏报告。B1 保留原三项检查，不补判 G4。禁止用旧报告补齐。
- 本机 CA P1：验收单项退化 ≤10%、平均退化 ≤5%；常规升版零退化且无不可比较项。两阶段都要求 G1–G4 通过。改善不抵消退化，不可比项必须披露并人工核对。项目建议升版还需实际改善，最终由用户决定，不自动部署。

### 已知限制

- 部分脚本、启动批处理与少量测试保留了开发机绝对路径（如 `E:\_AI`），异地运行需替换或配置对应路径。
- 评估计算与跑测可能需要本地模型、评估依赖与私有数据包；公开仓库只含代码、离线测试与测试 fixture。新基线尚未建立；授权首测需要本地模型/依赖就绪，并为 CA 配置覆盖整轮采集的超时。
- 「流式首音」仍在实现中，打断挂起；没有真实开播长跑数据。

### 不纳入版本库的本地文件

以下内容只在本地（或本地备份）保留，不提交到 Git（规则见 [`.gitignore`](./.gitignore)）：

- **私有配置与凭据**：`conf.yaml`（及 `conf.yaml.backup`、`*.bak*`）、`mcp_servers.json`、`.env*`、`*.key` / `*.pem` / `*.p12` / `*.pfx`、`credentials.json`、`api_keys.py`、`private/`——含本机服务地址、B 站 SESSDATA / room_ids、API key 等。
- **角色人设与训练档案**：`persona_lib.json`、`train_lib.json`（及各自备份）、`live_profile_lib.json` / `live_profile_state.json`、`live_program_lib.json` / `live_program_state.json` / `live_topic_state.json`、`prompt_bundle_state.json`——角色正文、训练提示、直播档案进度。
- **出包与音色资产**：`prompt_bundles/`、`prompt_bundles_archive/`、`live_profiles_archive/`、`models/*`（本机为指向本地模型目录的符号链接）——冻结包、模型权重与音色素材。
- **非默认本地素材**：`backgrounds/*`（保留默认图与 README）、`characters/*`（保留默认角色与 README）、`live2d-models/*`（保留 `mao_pro` / `shizuku`）、`avatars/*`——仅保留上游默认示例，本地新增的角色 / 背景 / 模型不入库。
- **对话与运行数据**：`logs/`（事件 / 轮次快照 / 探针结果）、`chat_history/`、`chat_test_history.json`、`runs/`、`cache/`、`z_Temp/`、`instrumentation*.json`——埋点快照、对话历史与跑测产物。
- **内部文档与交接说明**：`doc/`、`AGENTS.md`、`CLAUDE.md`、`BASELINE_STATUS.md`、`.gemini/`、`.cursor/`、`.github/`——当前树已移除（历史提交中仍可查看，见 [HISTORY.md](./HISTORY.md)）。
- **缓存与构建产物**：`.venv/`、`__pycache__/`、`.pytest_cache/`、`.ruff_cache/`、`tests/.tmp/`、`**/bin/`、`**/obj/`、`*.egg-info/`、`ruff_report.json`——可重建。
- **仓库外本地目录**：`Projects/VTuber/doc`（内部台账 / 评审 / 复盘）、`Workspaces`（世界设定 / 人设 / 语料）——不在代码仓库内，天然不入库。

> `tests/fixtures/`（最小测试数据）与 `assets/filler/`（垫话音频）属于可公开的测试 / 功能资产，会随仓库提交。

---

## 六、许可与致谢

- 本项目基于 [Open-LLM-VTuber](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber) 二次开发，沿用其 **MIT License**（见 [LICENSE](./LICENSE)，保留原作者版权声明）。
- Live2D 相关组件与示例模型遵循 [LICENSE-Live2D.md](./LICENSE-Live2D.md) 及 Live2D 官方许可。
- 上游对话前端来自 [Open-LLM-VTuber-Web](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber-Web)（git 子模块）。
- 项目演进过程见 [HISTORY.md](./HISTORY.md)。
