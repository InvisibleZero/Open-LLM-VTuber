# 当前评估基线状态

> **新人设「骄傲偏心型」评估候选 `pb_20261215_191319`：一次完整初始化 FAIL（`bundle` 否决），未建立基线。旧人设候选 `pb_20261215_104527` 的历史基线及六步复核 FAIL 均保留。当前 active：`pb_20261130_164707`，不变。**
>
> 更新：2026-12-15 19:16（UTC+08）。本页是基线、部署状态和验收结论的权威索引；接手先读本页和 [AGENTS.md](AGENTS.md)。

| 对象 | 身份与用途 | 最近状态与时间 |
| --- | --- | --- |
| 旧默认基线 `logs/probe/eval_baseline.json` | 旧人设历史；普通门禁不传 `--baseline` 时仍默认读取它。部分包 ID／判据的历史来源有冲突，未裁定；不是下行的候选基线。 | 本机记录最后更新 2026-12-09 21:24:25；2026-12-15 核对字节未变，未复跑。 |
| 旧人设候选基线 `logs/probe/eval_baseline_current_20261215_pb_104527.json` | `pb_20261215_104527` / `fc8fc8f26b75d482`；显式旧人设对照。不是 active 基线。[原脱敏 manifest](doc/eval-baseline-current.manifest.json) | 2026-12-15 初始化成功，来源 `f5a0507`；最后有效完整对照仍为 **FAIL**（见下）。本轮未复跑，字节未变。 |
| 新人设候选拟用路径 `logs/probe/eval_baseline_proud_affinity_20261215_pb_191319.json` | `pb_20261215_191319` / `34e4d66ff615df05`；独立不可部署评估包，不使用旧人设逐题棘轮作初始化对照。[新候选脱敏 manifest](doc/eval-baseline-proud-affinity.manifest.json) | 2026-12-15 19:16，一次六步 **FAIL**；未写文件，无基线 SHA-256。固定样本还出现无依据认熟和编造往事。不签包、不激活。[验收记录](doc/2026-12-15-骄傲偏心型人设评估.md) |
| 部署 active | `pb_20261130_164707`；与上述评估身份分开。 | 2026-12-15 核对指针和包字节未变，未实播或真实 TTS。 |

## 各基线的适用入口

- **旧默认**：底层 `python scripts/eval_gate.py --bundle <已核实的旧人设包ID> --baseline logs/probe/eval_baseline.json --json`。仅供明确选择的旧人设回溯；来源未裁定，不能据此复现已确认的历史身份。不要省略 `--bundle` 误用 active；若目标是可部署包，普通门禁不是只读入口。
- **旧人设候选**：`python scripts/reproduce_eval_baseline.py --bundle pb_20261215_104527 --baseline logs/probe/eval_baseline_current_20261215_pb_104527.json`。默认 `READY` 仅代表身份和资产预检，加 `--run` 才实际只读复核六步。[复核与缺资产说明](doc/eval-baseline-current.md)
- **新人设候选**：本轮已用 `python scripts/eval_gate.py --bundle pb_20261215_191319 --init-baseline logs/probe/eval_baseline_proud_affinity_20261215_pb_191319.json --json` 正式运行一次。命令仅供追溯，**不是重跑指令**；无新基线供比较。干净 clone 没有私有资产，不能把脱敏 manifest 当基线传入。

## 旧人设历史：不作废，不当新人设同一对照

- **原候选 `pb_20261215_104527`**：初始化通过率 90%，估算首音 p90/max 2.31s / 2.78s；此后有效比较六步均执行，`pack`、`rag`、`input`、`bundle`、`inject` PASS，`quality` **FAIL**：5×20 中位通过率 95%（累计 93/100），3 道历史通过题退化达棘轮否决线，估算首音 p90/max 2.19s / 2.90s。另有一次 Windows 回环守卫误挡导致近似切句，已判为无效证据。[原验收与诊断](doc/2026-12-15-最终技术债收尾验收.md#11-独立会话核验与回归诊断)
- **旧人设隔离包 `pb_20261215_163550`** / `dd437366f8d86139`：初次 RAG 无报告，整体 FAIL；离线 RAG 导入修复后对同一旧人设候选基线只复核一次，六步全 PASS。质量中位 100%，99/100 条硬通过，退化 0，B1 超长 1，估算首音 p90/max 2.31s / 2.78s。按原验收报告，旧候选→隔离包累计硬通过 93/100→99/100，B1 超长 7→1，Gold 完全命中 74→71、平均覆盖 77.5%→74.0%、回答字符中位 28→25。有内容偏短风险，非稳定性结论；未接受、未签包、未激活，没有单独的基线。[隔离包复核诊断](doc/2026-12-15-最终技术债收尾验收.md#12-离线-rag-修复与隔离包六步复核)
- **旧人工盲评**：[材料](doc/eval-human-review-material.md) · [指引](doc/eval-human-review-guide.md)。保留为旧人设的评审材料与历史证据，不再阻塞新人设验收，也不能替代新人设的内容检查。

## 既有收尾记录

交接计数 `1766 passed / 3 skipped` 和全仓 Ruff 133 项尚缺留档。收尾报告记载离线 `1825 passed / 4 deselected`；在 `20c6ebc` 重查 Ruff 0.14.14 为 129 项（128 E402、1 F401），formatter 仍有 92 个待格式化文件；Full Check 1/3/4 通过、2 阻塞、5/6/7/8 不通过。此次新人设测试另见[验收记录](doc/2026-12-15-骄傲偏心型人设评估.md)，不更新既有收尾结论或台账任务状态。
