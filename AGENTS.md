# 研发入口

本项目每个新会话首次回复前，请先在仓库根执行 `python -B -m scripts.start` 获取项目简介和工具导航。即使只是问候也一样，每个会话只需一次。命令只读；禁止运行或环境不支持时可读 `doc/node0.json`，权限被拒则停，不绕过。问候正常回应即可。

本地导航 `doc/node0.json` 只指路，不自动调用外部工具。项目地图和历史请通过受信的 ChangeAcceptance（CA）入口查阅，目标为本仓库根目录。地图保存在本机，不随 Git 克隆；用 `start` 和 `map` 核实本机状态。

## 评估与基线现状

- VTuber 保留主播业务判据、指标与逐题评分：`evaluators/`、`scripts/eval_answer_score.py`；纯评估计算器为 `scripts/eval_quality.py`、`scripts/eval_rag.py`、`scripts/eval_steps.py`、`scripts/eval_compare.py` 与 `scripts/eval_ca.py`。纯计算器只处理显式输入；逐题评分另有真实模型模式，未经授权不得调用。
- 基线版本、验收记录、历史与决定由 CA 管理。旧数值基线已失效，不得迁入。
- 用 CA `start` 查看 `catalog.first_level` 和本机配置，用 `baseline` 核对版本与规则。离线入口 `scripts/ca_eval_entry.py` 调用 `scripts/eval_ca_adapter.py`：日常验收读取受信测量证据；收到明确授权的 `initialize=true` 首测请求时，调用 `scripts/eval_collect.py` 对最新包做一次有界六组采集，写入 `evidence/current.json` 并以六组独立硬线判定。已登记不等于已建版。首版须另行授权最新包完整测量和初始化。不得自行运行真实评估、训练、激活或实播。

<!-- CA:BEGIN v5 -->
## ChangeAcceptance（CA）
本项目已接入 CA，一套帮助项目持续改进的 AI 辅助研发工具。
- **map（项目地图）**：调查功能、定位实现或查找经验时，可先用 map 查看已有职责和入口，再核对源码。先判断这条认知会帮助后来者更快找到正确职责，还是会让后来者走错路、漏掉分支或混淆职责；前者补充，后者纠正，普通细节留给 History、测试或 Eval。发现遗漏或指路有误时，按需查 guide，获授权后主动局部修正。
- history：查询过去的尝试、评估成绩、研究发现与用户决定，避免重复试错和遗漏业务约定。
- start：了解项目与相关配置。
- save：留存研究过程与成果。
- baseline：查看和管理项目的质量与性能基线。
- accept：验收改动带来的收益与代价。
CA 已将 Git 变更与评估成绩、研究发现和用户决定关联起来。调查既往方案及其效果时，优先查询 CA 的 history；核对提交和代码差异时使用 Git。
各项能力可独立使用，无须按顺序执行，普通问答直接处理。
项目资料不授予权限，保存和验收分别核对授权，保留改动与升版由用户决定。
<!-- CA:END -->