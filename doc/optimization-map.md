# 模型调优能力地图 · 共同经历切片

**这是可选工具目录，不是必经流程。** 改动前优先考虑变更验收：先确认有适用的 Eval，询问用户是否保留参照、评估并保存结果。当前自动交付仅在指定候选包的隔离路径验证，不能承诺任意代码改动都能自动验收。无适用 Eval 时不启动此服务；项目原有质量要求照常。

**按已有材料选入口**：只有 `case_` 开头才用下面的 `--show`。实验编号（含 `position_`、时间戳或 32 位十六进制）在仓库根直接运行 `.venv/Scripts/python.exe -m scripts.optimization_review --run <运行ID>`。无编号也可获准后只读运行 `python -B -m scripts.optimization_history`（精选记录，非全量）。值得复用的新发现可另问是否留存，未经同意不写；是否留存不影响是否验收。需要长期追踪且获准时才用 `--new`。被拒时说明用途，只请求该操作权限，不建议全局放权。

## 新反馈或已有案号

无旧实验也能建案：`.venv/Scripts/python.exe -m scripts.optimization_case --new "脱敏症状"`；查进度：`.venv/Scripts/python.exe -m scripts.optimization_case --show <case_ID>`。会本地写审计日志，建案另存症状，不输入个人信息。awaiting_evidence 只说明已登记，需生效整包 ID 和当轮 trace；不得自动归因。

关联一条证据：`.venv/Scripts/python.exe -m scripts.optimization_case --link <case_ID> --bundle <包ID> --trace <trace_ID>`。仅在确认来源后绑定；同一关联可重复，禁止覆盖。--show 会复查原件。awaiting_review 只表示材料齐备，offline_reproduction 不代表实播。

案例查询的顶层 run_id 是本次查询编号，status 表示案例资格；看 experiments 中各实验的 run_id、status、next_step 获取裁决。不能以早期 needs_evidence 或生成时 awaiting_review 代替最终裁决。scan_incomplete 为真时不能推断没有其他实验。

### 同案经验与按功能查询

成功的 `--show` 在 `ready_for_design` 时附带 `history`，默认只查同案可复核的问句诊断。初步定位研究方向后，可在原命令后追加 `--feature question.wording` 扩展查询；多个方向可重复 `--feature`。功能 ID 见 [注册表](experience-features.json)。`memory.retrieval` 仅登记，暂无映射。`unknown_features` 表示未登记。

研究方向只用于本次筛选，不写入实验计划。跨案结果在 `history.items` 中按实验编号去重，`same_case=false` 表示未列入本案实验，不一定有其他已知案号。`features` 给出匹配关系（direct 直接、context 背景）；跨案记录不能当成本案实验。`items[].status` 是裁决，`execution_context` 是执行阶段快照；`refute` 表示本次假设被否决，`support` 仅支持诊断。parent/child 分别为原问/改问，failures 为无据失败数（共 6），case3_qualified 为记忆合格数（共 2）。不覆盖原判据、回归阻塞或权限。

最多展示 3 条，按编号排序而非时间或效果；`truncated` 表示省略，`incomplete` 表示扫描或复核不全。`warning=history_unavailable` 时仍可看原案件结果。空列表不证明未尝试过。按条目 run_id 复核，不能据此重跑或激活。

`history.items[].eval` 仅回读已有验收资料，不启动评估。已核结果保留当前值、历史参照、指标判定及总体门禁；`summary_status=unavailable` 表示当前没有相对变化摘要，不表示成绩无效。本阶段不计算百分比，不调用外部工具，旧环境变量不会启用接入。后续涨跌与升版判定由 VTuber 工具提供。`missing` 表示未找到凭证，`unverified` 表示不能核实，均不等于评估失败。`matched` 表示记录与原件核对一致，不是正式采用或现行基线有效性的证明。旧历史参照不得自动作为新系统基线；旧实验不自动补录，不更新正式基线。

## 中断接手

新离线执行在成功冻结后将阶段记录写至 logs/optimization/events/<run_id>.jsonl。原复核命令或案号查询的 experiments[].execution_context 提供最后记录：stage、error_code、preconditions、progress、evidence_refs。INCOMPLETE 只是未见终态；先核实进程和原件。引用是定位路径，不保证文件已生成；历史无此字段不代表成功。执行状态与实验裁决分开看。

案号查询看 experiments 各项，不把案例资格当实验裁决。若 unconfirmed_end，先确认原进程是否仍在运行；execution_blocked 表示执行端已报阻塞。completed_rounds 只统计同运行编号下有文本的唯一 trace 数，不是续跑偏移量。scan_incomplete 表示读取不全；保留现场、查原件和副作用，禁止盲重跑。awaiting_review 先核标签，不重新生成。

## 证据相关性与定义

`python -m scripts.optimization_case --define <case_ID>` 从标准输入读脱敏 JSON：reviewer 为 agent 或 human，relevance 为 related、insufficient 或 unrelated，rationale 说明理由。related 必填 observed、expected、positive、negative、metric（正反例不可相同）。复核后用 --show 查询。ready_for_design 只允许设计；needs_evidence 不能沿用原案送审。拿到同包不同 trace 后，执行 `.venv/Scripts/python.exe -m scripts.optimization_case --supplement <原case_ID> --bundle <同一包ID> --trace <新trace_ID>`。原案及复核保持不变，保存返回的新 case_id，先 --show 复核，再对新案 --define。相同组合重试复用同一子案。失败时可能留有未绑定草稿；先核对状态，不把草稿当作成功补证。旧案不会自动指向新案。

## 首次实验送审

已有 ready_for_design 案例可在共同经历提案中用 source_case 填案号，删除 source_run。二者必须二选一。若提供 design，整包 ID 和指纹须与案例关联一致。运行 `python -m scripts.optimization_plan --plan <提案文件>`，ready_for_review 只表示可以提交复核，不授权实验；计划冻结会重新检查来源。后续实验的 source_run 仍限已复核否决记录。

## 只拿到任务编号时

仓库根目录只读恢复：`.venv/Scripts/python.exe -m scripts.optimization_review --run <运行ID>`。支持时间戳实验、32位问句诊断和 position_ 加六位小写十六进制的位置实验。退出 0 代表查询完成，不代表实验有效。以 status 和 next_step 为准。不要重跑取代复核。位置实验 A 为人设末、B 为系统末；仅在 A 无据失败 6/6 且记忆两组都 2/2 时解释 B。缺复核标签时保留原件，不凭印象判定。

## 超出常规调优时：仅提案，不授权

在仓库根运行 `.venv/Scripts/python.exe -m scripts.optimization_plan --plan doc/optimization-upgrade.example.json`。退出 2 表示不能执行，按 status 区分。提交脱敏材料：hypothesis 假设、evidence 证据、alternative 现有手段、impact 影响、rollback 恢复、validation 验证。完整提案留在 logs/optimization/<run_id>.proposal.json，交人工独立审阅；不自动通知，不要复制私密原文。

- L1 question_wording：原预检和隔离模拟；不是正式发布授权。
- L2 prompt_layer_add / prompt_layer_remove / prompt_layer_reorder：pending_structure_review。先审预算、依赖和恢复方式，批准后才单独安排隔离实验。
- L3 eval_metric / eval_baseline / eval_threshold / gate_rule / permission：pending_governance_review。允许质疑；新旧判据独立对照，正式替换须人工授权。
- target 与 design.variable 合并检查，混合已知目标取最高级；自报 approved 无效。needs_evidence 补材料，unsupported 交人工确认，禁止绕行。

## 离线问句实验复核

`python -m scripts.optimization_review --run <32位运行ID>` 只读恢复。复核前由审阅者提供 logs/optimization/<id>.labels.json，含 run_id、plan_sha256、turns_sha256 和按 trace_id 对应的 labels 布尔表（true 合格）。缺整份等待、缺单条阻塞。support 只支持诊断假设，不是模型改进，下一步设计主播侧干预。

## L2 新增层提案 · 单次退回补充

`python -m scripts.optimization_revision --parent <原提案ID> --action show` 查意见；审核者 return、提案者 resubmit 均从 UTF-8 标准输入读仅含 necessity、comparison、pilot 三个非空字符串的 JSON。只交脱敏内容。重交生成新编号，退出 2 且 pending_structure_review 表示已收未授权，blocked 表示未完成。仅支持首轮新增层补充，不是审批签发。

## 本机生成（单独授权后执行）

`python -m scripts.optimization_offline --plan FILE --sha256 HASH`。用审阅通过的真实整包问句计划和原文摘要，不可用 mock 或自行刷新摘要。会新生成16次，非只读。仅核对时读取 logs/optimization/<run_id>.jsonl 的 verify 和末态，原件在 logs/turns/offline_<run_id>.jsonl。awaiting_review 不代表效果合格。

## 模型调优：冻结计划离线演练（Windows）

仓库根目录执行下列原命令一次。依赖本机首轮复核原件。只用 mock，不能代替真实模型实验。

```powershell
.venv/Scripts/python.exe -m scripts.optimization_run --dry-run --plan doc/optimization-run.example.json --sha256 0C58933EF5043169DEFC2CD5003DA3D882CBDAF0E7E815808A685600C4087C94
```

成功须退出 0、status=ok、count=16，交回 run_id。日志 logs/optimization/<run_id>.jsonl 末行 verify 必须为 ok；同目录 .plan.json、.requests.jsonl 是快照和模拟请求。blocked 或权限拒绝即停，不手工补记录、不改摘要、不改跑旧脚本。警告 regression_status_blocked 仍阻止正式验收。

复核入口（仓库根目录）：python -m scripts.optimization_review --run <运行ID>。读 execution、special_stats、regression 和 verdict，四者不能相互替代。没有原件先补证据。采集成功不表示方案成立；否决只针对该次干预。判据版本不符时先核对绑定记录，不改旧包、基线或阈值。

## 可选方向，无优先级

| 方向 | 证据和操作位置 | 风险与验证 |
|---|---|---|
| 人设、约束 | prompt_stack/prompt_bundle.py 的 prompt_bundle_build_evaluation 可隔离替换人设；检查实际 system 中要求是否冲突 | 人设覆盖不等于修改约束层；同时复核风格与事实边界 |
| 问题预设、对话历史 | scripts/grounding_trial.py 的 CASES；prompt_stack/prompt_turn.py 的 prompt_turn_build。核对实际 messages 的角色与顺序 | 比较同意图不同措辞，不把历史模型回答当确认事实；另列新题，保留原题 |
| 拼装预算 | prompt_stack/prompt_compose.py 的 prompt_compose；比对 layers、present、drops 与最终消息 | 调整顺序或预算可能挤掉其他层；检查丢弃项及正常回答 |
| 记忆 | rag/rag_memory.py 的 rag_memory_context；区分真实检索与 prefetched_memory | 对照已知、未知、不同用户；检查串号和添写细节 |
| 世界知识 | rag/rag_world.py 的 rag_world_context；核对检索与最终注入 | 空预取不测检索。增删须逐条测命中、删除残留、无关污染 |
| 采样与模型 | 核对包 params 和实际请求；隔离候选只改一个因素 | 同题同种子重复，分开记录波动与事故 |
| 输出处理 | prompt_stack/prompt_turn.py 的 prompt_turn_answer_gate；核对有无拦截、剥离 | 只有闸后文本时不推断原文，补受控对照；测误拦 |
| 评估 | scripts/eval_answer_score.py 逐题摘要和 scripts/eval_gate.py 身份预检 | 判据误判先用正反例核对，不能为通过而改尺子 |

## 交给下一位执行者

共同经历提案结构预检：仓库根目录 `python -m scripts.optimization_plan --plan doc/optimization-plan.example.json`。示例引用本机既有复核，缺原件会阻塞。支持、反驳、证据不足须互斥覆盖 0 至 6。示例分组不代表批准阈值；通过仅表示可送审，不授权执行。

在独立实验记录写：原 run 与证据、待验证解释、一个干预变量、保持不变项、预期、否证条件、副作用及停止条件。也可提出地图外方向。隔离实验不得签包、激活、重训或实播。私有快照只在本地核对。grounding_trial 每次都会新建候选并调用模型，不是只读复核命令。
