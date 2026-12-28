# 研发入口

本项目每个新会话首次回复前，请先在仓库根执行 `python -B -m scripts.start` 获取项目简介和工具导航。即使只是问候也一样，每个会话只需一次。命令只读；禁止运行或环境不支持时可读 `doc/node0.json`，权限被拒则停，不绕过。问候正常回应即可。

本地导航独立运行，按导览阅读 `doc/node0.json`，不安装或调用外部工具。ChangeAcceptance 已按下方 v5 接入；项目内脚本不读取旧环境变量调用外部工具。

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

## 评估与基线现状

- VTuber 保留主播业务判据、指标与逐题评分：`evaluators/`、`scripts/eval_answer_score.py`；纯评估计算器为 `scripts/eval_quality.py`、`scripts/eval_rag.py`、`scripts/eval_steps.py`、`scripts/eval_compare.py` 与 `scripts/eval_ca.py`。这些模块只处理显式输入，不运行模型或完整 Eval。
- 通用基线版本、验收记录、历史与决定由 ChangeAcceptance（CA）管理；旧本地验收层与全部旧数值基线均已退役，禁止迁移任何旧 numeric 值。
- **最新数值基线尚未建立**，需另行授权最新包全套 Eval 后经 CA 的 registry/initialize 流程建立。当前未配置 `.change-acceptance/eval/eval.py`，`scripts/eval_ca.py` 只提供纯 Python 指标类型与计算 API；未运行真实模型、完整 Eval、训练、激活或实播。
