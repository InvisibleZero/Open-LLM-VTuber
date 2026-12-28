# 研发入口

本项目每个新会话首次回复前，请先在仓库根执行 `python -B -m scripts.start` 获取项目简介和工具导航。即使只是问候也一样，每个会话只需一次。命令只读；禁止运行或环境不支持时可读 `doc/node0.json`，权限被拒则停，不绕过。问候正常回应即可。

本地导航独立运行，按导览阅读 `doc/node0.json`，不安装或调用外部工具。旧本地验收层与旧数值基线清理已完成，ChangeAcceptance 待正式接入；项目内脚本不读取旧环境变量调用外部工具。

## 评估与基线现状

- VTuber 保留主播业务判据、指标与逐题评分：`evaluators/`、`scripts/eval_answer_score.py`；纯评估计算器为 `scripts/eval_quality.py`、`scripts/eval_rag.py`、`scripts/eval_steps.py`、`scripts/eval_compare.py` 与 `scripts/eval_ca.py`。这些模块只处理显式输入，不运行模型或完整 Eval。
- 通用基线版本、验收记录、历史与决定拟由 ChangeAcceptance（CA）管理；CA 待正式接入，旧本地验收层与全部旧数值基线均已清理退役，禁止迁移任何旧 numeric 值。
- **最新数值基线尚未建立**，需正式接入 CA 并另行授权最新包全套 Eval 后经 CA 的 registry/initialize 流程建立。当前未配置 `.change-acceptance/eval/eval.py`，`scripts/eval_ca.py` 只提供纯 Python 指标类型与计算 API；未运行真实模型、完整 Eval、训练、激活或实播。
