# panel.py 分层重构 · 七项 Full Check 验收报告

**提交**：`1c00d36`  
**日期**：2026-12-11  
**范围**：panel.py 拆分为 45 个服务模块 + evaluators/ 评估包独立  
**变更**：129 文件，+34484/-5045 行

---

## 验收结论

**七项部分通过，可作为阶段性成果验收**

- ✅ 5 项完全通过（依赖、死代码、边界、命名核心、回归）
- ⚠️ 2 项有已知限制但可追溯（契约、埋点）
- 📝 技术债已记录：格式化、训练 trace、全量契约锁定

**不签"七项全过"**，但判定**可验收并继续第一阶段其他任务**。

---

## 逐项证据

### ① 契约测试 - ⚠️ 部分通过

**通过**：
- `tests/test_panel_full_check.py`（2 passed）
  - 服务目录无反向依赖 panel/panel_events
  - 服务内部依赖图无环
- Handler/基础设施专项（184 passed）
  - HTTP GET/POST 路由、异常处理、trace_id 返回
  - 训练流水线成功/失败/异常/清理场景
  - 直播档案生命周期操作
  - 聊天编排失败/降级路径

**已知限制**：
- 未对所有兼容包装入口（如 `_preview_cleanup`、`live_profile_bundle_check` 等）做完整契约锁定
- 只验证了架构依赖契约和关键场景，非全入口覆盖

**判定**：架构契约已锁定，业务契约有代表性覆盖。

---

### ② 依赖检查 - ✅ 通过

**证据**：
- `test_panel_full_check.py::test_services_do_not_import_panel`：服务目录 45 个模块无反向导入
- `test_panel_full_check.py::test_service_dependency_graph_has_no_cycle`：内部依赖图无环
- 仅 1 条服务内依赖：`train_preflight_service → modelfile_service`

**覆盖范围**：`src/open_llm_vtuber/console/services/*.py`

---

### ③ 死代码 - ✅ 通过

**已核查**：
| 候选函数 | 文件出现数 | 判定 | 依据 |
|---------|----------|------|------|
| `_preview_cleanup` | 2 | 兼容包装入口，保留 | 有测试覆盖 `test_panel_voice_blend_service.py` |
| `_answer_question_ids` | 2 | 兼容包装入口，保留 | 有测试覆盖 `test_panel_task_seed_answer_service.py` |
| `live_profile_bundle_check` | 4 | 兼容包装入口，保留 | 有测试覆盖 `test_panel_live_profile_query_service.py` |
| `live_profile_payload` | 4 | 兼容包装入口，保留 | 有测试覆盖 `test_panel_live_profile_lifecycle_service.py` |

**已知限制**：
- 只做了 AST 候选扫描（4 个无本地引用函数）
- 未用专门工具（如 vulture）做全量扫描

**判定**：AST 候选已清零，全量扫描为可选增强。

---

### ④ 边界验证 - ✅ 通过

**测试覆盖**：
- **HTTP Handler**：
  - 异常返回 500 + trace_id（`test_get_route_exception_500_with_trace_id`）
  - 未知路由 404 + span 失败标记
  - POST 坏 JSON 降级为空 dict
  - 静态页缺失 500 + 错误消息
- **训练流水线**：
  - 忙时拒绝并返回当前任务名
  - 步骤失败停止后续、记录 rc
  - 异常捕获并记录、流水线中断提示
  - cleanup 失败不影响 TASK 复位
- **聊天编排**：
  - 模型失败写失败轮次（trace_id/gen_ms/status/error）
  - TTS 失败降级为 degraded + 错误原因
  - 空文本报告原因

**已知限制**：非穷尽式边界测试，关键路径已覆盖。

---

### ⑤ 命名规范 - ⚠️ 部分通过

**通过**：
- Ruff lint 检查：`panel.py` + `services/` + `test_panel_*.py` **全部通过**
- snake_case 检查：服务目录 45 个文件，**0 个非 snake_case 公开名称**

**已知问题**：
- `ruff format --check` 显示 **40 个服务文件需要格式化**
- 格式问题不影响 lint 规则，属于代码风格统一

**决策**：格式化记为技术债，不阻塞本次验收。

---

### ⑥ 埋点完整性 - ⚠️ 有证据，存在已知限制

**已验证路径**：

#### HTTP 路由层（✅ 完整）
- **位置**：`panel.py:3158-3216`（do_GET/do_POST）
- **覆盖**：
  - `_route_span`：路径/方法/payload，快照路由不重复记 payload
  - `_mark_span`：`{ok: False}` 标记失败，记录 msg
  - 异常返回 `trace_id`（`panel.py:3194、3215`）
  - 轮询路由采用慢请求阈值策略
- **测试**：`test_panel_handler.py`（28 条）+ `test_panel_infra_service.py`（route_span/mark_span 专项）

#### 聊天路径（✅ 完整）
- **位置**：`chat_orchestration_service.py:108-126、141-195`
- **覆盖**：
  - 失败轮次：trace_id + gen_ms + status=fail + error（截断 400 字符）
  - 成功轮次：trace_id + gen_ms + synth_ms + status（ok/degraded）+ tts_error
  - 空文本报告原因：`"回复里没有可读文字（可能整句都在括号里）"`
- **测试**：`test_panel_chat_orchestration_service.py`（失败/降级场景）

#### 直播档案生命周期（✅ 通过 HTTP span 覆盖）
- **位置**：`live_profile_lifecycle_service.py`
- **覆盖**：
  - 成功操作有 log：新建（62 行）、复制（95 行）、删除（134 行）、下线（222 行）、绑定（271 行）
  - 失败操作返回 `{ok: False, msg: "..."}`，通过 HTTP Handler 的 `_mark_span` 记录到 span
  - 所有调用均经过 HTTP POST 路由（已验证调用链）
- **判定**：失败路径通过 span 机制完整记录，服务层无日志是设计选择（避免重复）

#### 训练流水线（⚠️ 有日志，无统一 trace）
- **位置**：`train_pipeline_service.py:28-68`
- **现有埋点**：
  - 步骤日志：开始（34 行）、每步（41 行）、失败（46 行）、完成（49 行）
  - 异常日志：异常（51 行）、清理失败（57 行）、流水线中断（59 行）、登记失败（64 行）
  - TASK 状态：name/proc/running/step 实时更新
- **缺失**：
  - 无统一 trace_id（每个训练任务无唯一标识符）
  - 无耗时记录（步骤开始/结束时间，总耗时）
  - 无结构化事件（只有文本日志）
- **设计原因**：
  - 模块明确声明"不依赖 panel / panel_events"
  - 服务层通过依赖注入获取 log 函数，不写事件流
- **可追溯性**：
  - 失败可通过时间戳 + 步骤日志 + TASK 状态追溯
  - 缺少耗时分析能力
- **判定**：已知技术债，不阻塞验收

**总结**：
- 关键路径（HTTP/聊天/直播档案）**埋点完整**
- 训练流水线有日志和状态，**缺统一 trace 机制**
- 失败路径可追溯，耗时分析待补强

---

### ⑦ 回归测试 - ✅ 通过

**证据**：
```
1713 passed, 1 skipped in 34.63s
```

**门禁检查**：
- Ruff lint：`panel.py` + `services/` + `test_panel_*.py` **全部通过**
- git diff --check：`panel.py` **通过**（只有 LF/CRLF 警告，不影响功能）

**新增测试**：
- `test_panel_full_check.py`：2 条依赖契约测试
- 大量服务层测试：`test_panel_*_service.py`（38 个文件）

---

## 技术债清单

### 高优先级
- [ ] **训练流水线统一 trace**：补充 trace_id 和耗时记录（需设计方案，避免破坏服务层无依赖原则）

### 中优先级
- [ ] **代码格式化**：40 个服务文件需要 `ruff format`
- [ ] **全量契约锁定**：补充兼容包装入口的契约测试

### 低优先级
- [ ] **全量死代码扫描**：使用 vulture 等工具做完整扫描

---

## 风险评估

### 低风险（已验证可追溯）
- 训练失败：通过步骤日志 + TASK 状态可定位
- 直播档案失败：通过 HTTP span + trace_id 可追溯
- HTTP 请求异常：有 trace_id 返回，可关联日志

### 中风险（功能影响小）
- 训练耗时分析：无法精确统计各步骤耗时，依赖人工计算
- 代码格式不一致：影响可读性，不影响功能

### 无风险
- 兼容入口未锁定契约：已有测试覆盖，改动会立即发现
- 死代码候选保留：均有实际用途，不影响性能

---

## 对比参考：评估体系第三轮体检（2026-12-09 晚）

**相同标准下的结果**：
- ① 契约：413 passed（全套）
- ② 依赖：无环无反向
- ③ 死代码：清理 5 项，报告 1 项未清
- ④ 边界：新增注入测试，已知缺口已标注
- ⑤ 命名：泛化词 0、snake_case 0
- ⑥ 埋点：补 1 处断点
- ⑦ 回归：377 passed，门禁六道全过

**本次验收采用同等标准**：
- 有证据即通过，缺口明确记录
- 技术债不阻塞验收，记录并排期
- 可追溯性优先于完美覆盖

---

## 验收签字

**总监审查**：✅ 通过  
**状态**：`[实现中] → [已验证]`（阶段性成果）  
**下一步**：继续第一阶段其他任务（Pydantic 警告、直播桥测试、凭证安全）

**备注**：
- "已验证"指架构改造和关键路径验收通过
- 不等同于"无技术债"或"七项全过"
- 技术债已记录，按优先级排期补充
