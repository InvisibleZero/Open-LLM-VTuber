# 当前评估基线状态

> **最新有效六步复核：FAIL（quality 否决）。当前 active：`pb_20261130_164707`。**
>
> 本页是仓库对当前基线、部署状态和验收结论的权威索引。每次接手先读本页和 [AGENTS.md](AGENTS.md)，再开始工作。

| 对象 | 当前记录 |
| --- | --- |
| 候选包 | `pb_20261215_104527`，指纹 `fc8fc8f26b75d482`，未激活 |
| 已建立的基线 | 来源提交 `f5a0507`。仓库只跟踪脱敏 manifest，候选包来源提交及身份细节以该清单为准。[基线 manifest](doc/eval-baseline-current.manifest.json) |
| 本机真实基线日志 | `logs/probe/eval_baseline_current_20261215_pb_104527.json`（仓库相对路径，Git 忽略） |
| 当前部署 | active 仍是 `pb_20261130_164707` |

## 最新有效完整复核（2026-12-15）

- 六步均实际执行。`pack`、`rag`、`input`、`bundle`、`inject` 为 PASS，`quality` 为 **FAIL**。5 轮 × 20 题共 100 次作答，通过率 95%，仍有 3 道历史基线通过题退化，触发棘轮否决。基线已成功初始化，本次比较整体 FAIL。[最终验收报告](doc/2026-12-15-最终技术债收尾验收.md)
- 估算首音 p90/max 为 **2.19s / 2.90s**（有效复核的报告和原始门禁记录）。**2.31s / 2.78s** 是初始化样本在 manifest 中的估算首音，初始化样本的通过率为 90%。实播和真实 TTS 待验。[基线 manifest](doc/eval-baseline-current.manifest.json)
- 首次守卫误挡 Windows `asyncio` 内部回环，触发近似切句，该次结果作废，不能作为通过证据。[最终验收报告](doc/2026-12-15-最终技术债收尾验收.md)

## 收尾检查

- 交接给出的收尾计数为 `1766 passed / 3 skipped` 和 Ruff 全仓 133 项（132 E402、1 F401），尚缺对应留档。已提交报告记录其离线运行 `1825 passed / 4 deselected` 和全仓 Ruff 129 项（128 E402、1 F401）。本次文档修正前在 `20c6ebc` 重查 Ruff 0.14.14，得到 129 项，formatter 仍有 92 个文件待格式化。Full Check 状态为 1/3/4 通过、2 阻塞、5/6/7/8 不通过。[最终验收报告](doc/2026-12-15-最终技术债收尾验收.md)

## 只读复核

显式传入 `--bundle pb_20261215_104527` 和 `--baseline` 指向表中的真实基线。默认只预检（`READY`），加 `--run` 才执行六步门禁。缺少私有模型、候选包、数据集、外部约束或本地基线等原始资产时，干净 clone 的预检或复核只能得到 `BLOCKED`。脱敏 manifest 用于校验身份。[只读脚本](scripts/reproduce_eval_baseline.py) · [复核说明](doc/eval-baseline-current.md)
