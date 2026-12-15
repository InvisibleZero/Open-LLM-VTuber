# 复核 2026-12-15 旧人设候选评估基线（只读）

这是旧人设历史对照，不用于「骄傲偏心型」候选的初始化或跨人设逐题比较。新人设状态见[基线状态索引](../BASELINE_STATUS.md)。

这不是部署、激活、签包或初始化的入口。候选是 `pb_20261215_104527`，基线为 `logs/probe/eval_baseline_current_20261215_pb_104527.json`；创建该基线时的 Git HEAD 是 `f5a0507484cb0cf4cf684a9890f6cc23679cba7a`，判据版本 `j17cd8ad1d9`。现有部署的 active `pb_20261130_164707` 不参与目标选择。脱敏的[清单](eval-baseline-current.manifest.json)含样本统计和指纹，不含真实问答、提示词、音色或凭证，不是能传给门禁的基线文件。

## 在仓库根目录执行

```powershell
uv sync --locked
uv run --no-sync python -X utf8 scripts/reproduce_eval_baseline.py --help
uv run --no-sync python -X utf8 scripts/reproduce_eval_baseline.py --bundle pb_20261215_104527 --baseline logs/probe/eval_baseline_current_20261215_pb_104527.json
uv run --no-sync python -X utf8 scripts/reproduce_eval_baseline.py --bundle pb_20261215_104527 --baseline logs/probe/eval_baseline_current_20261215_pb_104527.json --run
```

也可用已安装项目依赖的 `python`（本次为 3.10.22）；`uv sync` 可能需要网络来安装依赖，评估不下载模型。默认 `READY` / 0 只表示预检通过，请勿当成复核 PASS；`--run` 进入现有六步门禁，0 为六步通过，1 为完整运行但有判定失败，2 为阻塞（包括不完整证据）。底层等价调用是 `python scripts/eval_gate.py --bundle pb_20261215_104527 --baseline logs/probe/eval_baseline_current_20261215_pb_104527.json --json`，但直接调用没有本入口的严格文件/来源及证据校验。不要在复核时添加 `--skip`、`--accept`、`--init-baseline` 或 `--model`；底层的 `--check-only` 属于另一条初始化资格流程，不适用于本次基线比较。

## 干净 clone 缺什么，如何准备

有权人员应从内部评估资产保管者取得**原始评估快照**，保存在本地，不通过 Git、公开问题、聊天或环境变量提供真实凭证。只有仓库时，可以执行 `--help` 并验证缺资产返回 `BLOCKED`，不能做模型复现。

| 资产 | 本地准备方法 |
|---|---|
| 原始基线 JSON | 复制至上述 `logs/probe/` 路径，原字节（包括换行）须与公开 SHA-256 一致。不要手改、重建、调阈值或用其他历史基线代替。|
| 候选包和声音文件 | 恢复 `prompt_bundles/pb_20261215_104527.json`，及其引用的 `prompt_bundles/_voices/` 文件（按包内指纹验证）；不要导入为 active，也不要替换本机部署配置。仓库的 `assets/filler/_meta.json` 和已有 WAV 也须能与候选包音色对应。缺失时由资产管理员补配套文件，不启动 TTS 补造。|
| 质量题集／规则 | 现有评分器读取 Windows `E:/_AI/Workspaces/Datasets/seeds/question-v1/questions.jsonl`（只按现有 `role=regression`、原顺序 20 题，匹配清单摘要）；判据读取 `E:/_AI/Workspaces/World/shenqinghan/constraints.md`。仓库内 `tests/answer_gold.jsonl` 仍辅助统计。不要复制题目进 Git。|
| RAG 输入／嵌入模型 | `scripts/rag_eval.py:27–30`：仓库向上三级后的 `Workspaces/World/shenqinghan/{world.db,eval_cases.jsonl}`；是本地验证的快照字节摘要，不是基线原 JSON 当时自带的元数据。请用停止写入后获取的无 WAL 快照。复制 `BAAI/bge-small-zh-v1.5` 与 `BAAI/bge-reranker-base` 的完整 Hugging Face 缓存（清单记录本机复核 revision）；可以用 `RAG_MODEL_HOME` 指向缓存根目录。不要只造一个空文件绕过预检。|
| 本地 Ollama | 已授权人员在本机 `127.0.0.1:11434` 提供清单的确切模型（历史环境 Ollama 0.40.6），复制/恢复具备相同 tag、完整模型 manifest 摘要且采样默认参数相等的模型快照，不能只下载一个同名基础模型。预检只走本地 `/api/tags`、`/api/show`，不调生成。|
| Git 与判据字节 | 使用有基线和包来源提交的非浅 clone（后继 HEAD 合法）；原 `judge_version` 对文件**字节**取指纹，若 checkout 换行不同，会安全阻塞。已验证本机：`evaluators/similarity.py`、`tests/eval_cases.jsonl`、`tests/constraint_lexicon.json` 是 LF，清单涉及的另外九个判据 Python 文件以及 `tests/abuse_lexicon.json` 是 CRLF；外部 `constraints.md` 保持快照字节。建议在专用 checkout 由资产管理员对照这些字节准备，不改判据语句、不改版本算法、不提交换行变化。|

回归沿用原采样：质量 5 轮 × 20 题不设显式 seed，不保证逐次相同；出包 12 条 + 垫话使用现有重复与种子设置，注入行为 20+20 条。不要更改切句器环境覆盖（`VTUBER_SPLIT_ELLIPSIS`、`VTUBER_SPLIT_LONG`、`VTUBER_SPLIT_LONG_CHARS` 使用默认），不要并行调同一模型或从私有结果挑通过的样本。首音是切句的**估算值**，不是实播或真 TTS 延迟。模型生成和日志会使用／包含私有测试素材；仅把脱敏摘要对外，报告文件保留在忽略的 `logs/probe/`，本入口不回显子进程样本。

本地完整复核见[收尾验收](2026-12-15-最终技术债收尾验收.md)：六步均实际执行，质量项的逐题退化达到原有否决门槛，**不是 PASS**。初次守卫设置误挡 Windows `asyncio` 内部回环，产生近似切句，不能采纳为通过证据。
