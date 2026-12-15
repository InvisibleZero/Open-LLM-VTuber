# 2026-12-15 Ruff 全仓检查附表

Ruff 0.14.14；全仓检查模式；所有路径相对仓库。仅列文件、规则与行号，不包含文件内容。

## 清理前：`ruff check .`
| 文件 | 规则 | 项数 | 行号 |
|---|---|---:|---|
| `evaluators/constraints.py` | F401 | 1 | 33 |
| `scripts/eval_accept.py` | E402 | 3 | 57, 66, 68 |
| `scripts/eval_answer_score.py` | E402 | 4 | 44, 53, 54, 55 |
| `scripts/eval_intake_check.py` | E402 | 1 | 33 |
| `scripts/eval_overfit_check.py` | E402 | 1 | 20 |
| `scripts/eval_pack_check.py` | E402 | 1 | 32 |
| `scripts/eval_reply_judge.py` | E402 | 1 | 18 |
| `scripts/eval_synth_probe.py` | E402 | 1 | 44 |
| `scripts/eval_teacher_audit.py` | E402 | 1 | 37 |
| `scripts/game_runner.py` | E741 | 2 | 111, 154 |
| `scripts/prompt_bundle_build.py` | E402 | 1 | 22 |
| `scripts/prompt_bundle_regression.py` | E402 | 2 | 37, 44 |
| `scripts/prompt_bundle_rollback_check.py` | E402 | 3 | 28, 29, 37 |
| `scripts/prompt_inject_regression.py` | E402 | 1 | 34 |
| `scripts/prompt_layer_report.py` | E402 | 1 | 27 |
| `scripts/prompt_stack_smoke.py` | E402 | 1 | 25 |
| `scripts/prompt_tail_ab.py` | E402 | 2 | 29, 30 |
| `scripts/rag_build.py` | E402 | 1 | 19 |
| `scripts/rag_eval.py` | E402 | 1 | 25 |
| `scripts/rag_matrix.py` | E402 | 2 | 29, 30 |
| `scripts/rag_quality.py` | E402 | 1 | 51 |
| `scripts/rag_rerank_bench.py` | E402 | 1 | 18 |
| `scripts/rag_verdict.py` | E402 | 2 | 28, 34 |
| `tests/test_broadcast.py` | E402 | 2 | 15, 16 |
| `tests/test_eval_live_inject.py` | E402 | 1 | 29 |
| `tests/test_evaluators_contract.py` | E402 | 1 | 34 |
| `tests/test_live_pack.py` | E402 | 3 | 17, 18, 19 |
| `tests/test_live_profile_bundle.py` | E402 | 3 | 17, 18, 19 |
| `tests/test_moegirl_server.py` | E402 | 1 | 17 |
| `tests/test_pack_temperature.py` | E402 | 3 | 31, 32, 33 |
| `tests/test_panel_bridge_config_service.py` | E402 | 1 | 24 |
| `tests/test_panel_bridge_runtime_service.py` | E402 | 1 | 27 |
| `tests/test_panel_chat_orchestration_service.py` | E402 | 1 | 38 |
| `tests/test_panel_chat_service.py` | E402 | 2 | 41, 42 |
| `tests/test_panel_config_service.py` | E402 | 3 | 19, 20, 220 |
| `tests/test_panel_corpus_service.py` | E402 | 1 | 31 |
| `tests/test_panel_desk_service.py` | E402 | 1 | 33 |
| `tests/test_panel_http_adapters.py` | E402 | 3 | 30, 285, 286 |
| `tests/test_panel_http_business_service.py` | E402 | 4 | 20, 21, 503, 504 |
| `tests/test_panel_index_runtime_service.py` | E402 | 1 | 31 |
| `tests/test_panel_index_synth_service.py` | E402 | 1 | 30 |
| `tests/test_panel_json_io.py` | E402 | 1 | 28 |
| `tests/test_panel_live_profile_lifecycle_service.py` | E402 | 2 | 40, 41 |
| `tests/test_panel_live_profile_query_service.py` | E402 | 3 | 36, 37, 38 |
| `tests/test_panel_main.py` | E402 | 1 | 22 |
| `tests/test_panel_model_lifecycle_service.py` | E402 | 2 | 34, 35 |
| `tests/test_panel_model_meta.py` | E402 | 1 | 29 |
| `tests/test_panel_model_service.py` | E402 | 1 | 20 |
| `tests/test_panel_modelfile_io.py` | E402 | 1 | 29 |
| `tests/test_panel_modelfile_service.py` | E402 | 2 | 25, 252 |
| `tests/test_panel_ollama_runtime_service.py` | E402 | 1 | 35 |
| `tests/test_panel_pack_broadcast_service.py` | E402 | 4 | 39, 40, 41, 42 |
| `tests/test_panel_persona_operations_service.py` | E402 | 1 | 34 |
| `tests/test_panel_persona_service.py` | E402 | 2 | 20, 238 |
| `tests/test_panel_prompt_mutation_service.py` | E402 | 1 | 33 |
| `tests/test_panel_prompt_view_service.py` | E402 | 1 | 32 |
| `tests/test_panel_rag_console_service.py` | E402 | 1 | 39 |
| `tests/test_panel_server_runtime_service.py` | E402 | 1 | 29 |
| `tests/test_panel_source_mutation_service.py` | E402 | 1 | 43 |
| `tests/test_panel_source_service.py` | E402 | 1 | 37 |
| `tests/test_panel_task_seed_answer_service.py` | E402 | 1 | 46 |
| `tests/test_panel_train_pipeline_service.py` | E402 | 2 | 29, 769 |
| `tests/test_panel_train_preflight_service.py` | E402 | 2 | 21, 301 |
| `tests/test_panel_voice_blend_service.py` | E402 | 1 | 39 |
| `tests/test_panel_voice_file_service.py` | E402 | 1 | 38 |
| `tests/test_panel_voice_meta_service.py` | E402 | 2 | 30, 464 |
| `tests/test_prompt_pack.py` | E402 | 1 | 16 |
| `tests/test_prompt_pack_structure.py` | E402 | 1 | 30 |
| `tests/test_prompt_stack_bundle.py` | E402 | 3 | 14, 15, 25 |
| `tests/test_prompt_stack_compose.py` | E402 | 2 | 14, 26 |
| `tests/test_prompt_stack_data.py` | E402 | 1 | 25 |
| `tests/test_prompt_stack_turn.py` | E402 | 2 | 17, 18 |
| `tests/test_rag_gate.py` | E402 | 1 | 9 |
| `tests/test_rag_inject.py` | E402 | 2 | 13, 14 |
| `tests/test_rag_memory.py` | E402 | 2 | 17, 18 |
| `tests/test_rag_world.py` | E402 | 1 | 16 |
| `tests/test_tool_e2e_fake_weather.py` | E402 | 6 | 18, 19, 20, 21, 22, 23 |
| `tests/test_tool_executor_guards.py` | E402 | 4 | 16, 17, 18, 19 |
| `tests/test_tool_gate.py` | E402 | 1 | 18 |
| `tests/test_tool_guard.py` | E402 | 1 | 13 |
| `tests/test_tool_scopes.py` | E402 | 1 | 11 |
## 清理后：`ruff check .`
| 文件 | 规则 | 项数 | 行号 |
|---|---|---:|---|
| `evaluators/constraints.py` | F401 | 1 | 33 |
| `scripts/eval_accept.py` | E402 | 3 | 57, 66, 68 |
| `scripts/eval_answer_score.py` | E402 | 4 | 44, 53, 54, 55 |
| `scripts/eval_reply_judge.py` | E402 | 1 | 18 |
| `scripts/eval_synth_probe.py` | E402 | 1 | 44 |
| `scripts/eval_teacher_audit.py` | E402 | 1 | 37 |
| `scripts/prompt_bundle_build.py` | E402 | 1 | 22 |
| `scripts/prompt_bundle_regression.py` | E402 | 2 | 37, 44 |
| `scripts/prompt_bundle_rollback_check.py` | E402 | 3 | 28, 29, 37 |
| `scripts/prompt_inject_regression.py` | E402 | 1 | 34 |
| `scripts/prompt_layer_report.py` | E402 | 1 | 27 |
| `scripts/prompt_stack_smoke.py` | E402 | 1 | 25 |
| `scripts/prompt_tail_ab.py` | E402 | 2 | 29, 30 |
| `scripts/rag_build.py` | E402 | 1 | 19 |
| `scripts/rag_eval.py` | E402 | 1 | 25 |
| `scripts/rag_matrix.py` | E402 | 2 | 29, 30 |
| `scripts/rag_quality.py` | E402 | 1 | 51 |
| `scripts/rag_rerank_bench.py` | E402 | 1 | 18 |
| `scripts/rag_verdict.py` | E402 | 2 | 28, 34 |
| `tests/test_broadcast.py` | E402 | 2 | 15, 16 |
| `tests/test_eval_live_inject.py` | E402 | 1 | 29 |
| `tests/test_evaluators_contract.py` | E402 | 1 | 34 |
| `tests/test_live_pack.py` | E402 | 3 | 17, 18, 19 |
| `tests/test_live_profile_bundle.py` | E402 | 3 | 17, 18, 19 |
| `tests/test_moegirl_server.py` | E402 | 1 | 17 |
| `tests/test_pack_temperature.py` | E402 | 3 | 31, 32, 33 |
| `tests/test_panel_bridge_config_service.py` | E402 | 1 | 24 |
| `tests/test_panel_bridge_runtime_service.py` | E402 | 1 | 27 |
| `tests/test_panel_chat_orchestration_service.py` | E402 | 1 | 38 |
| `tests/test_panel_chat_service.py` | E402 | 2 | 41, 42 |
| `tests/test_panel_config_service.py` | E402 | 3 | 19, 20, 220 |
| `tests/test_panel_corpus_service.py` | E402 | 1 | 31 |
| `tests/test_panel_desk_service.py` | E402 | 1 | 33 |
| `tests/test_panel_http_adapters.py` | E402 | 3 | 30, 285, 286 |
| `tests/test_panel_http_business_service.py` | E402 | 4 | 20, 21, 503, 504 |
| `tests/test_panel_index_runtime_service.py` | E402 | 1 | 31 |
| `tests/test_panel_index_synth_service.py` | E402 | 1 | 30 |
| `tests/test_panel_json_io.py` | E402 | 1 | 28 |
| `tests/test_panel_live_profile_lifecycle_service.py` | E402 | 2 | 40, 41 |
| `tests/test_panel_live_profile_query_service.py` | E402 | 3 | 36, 37, 38 |
| `tests/test_panel_main.py` | E402 | 1 | 22 |
| `tests/test_panel_model_lifecycle_service.py` | E402 | 2 | 34, 35 |
| `tests/test_panel_model_meta.py` | E402 | 1 | 29 |
| `tests/test_panel_model_service.py` | E402 | 1 | 20 |
| `tests/test_panel_modelfile_io.py` | E402 | 1 | 29 |
| `tests/test_panel_modelfile_service.py` | E402 | 2 | 25, 252 |
| `tests/test_panel_ollama_runtime_service.py` | E402 | 1 | 35 |
| `tests/test_panel_pack_broadcast_service.py` | E402 | 4 | 39, 40, 41, 42 |
| `tests/test_panel_persona_operations_service.py` | E402 | 1 | 34 |
| `tests/test_panel_persona_service.py` | E402 | 2 | 20, 238 |
| `tests/test_panel_prompt_mutation_service.py` | E402 | 1 | 33 |
| `tests/test_panel_prompt_view_service.py` | E402 | 1 | 32 |
| `tests/test_panel_rag_console_service.py` | E402 | 1 | 39 |
| `tests/test_panel_server_runtime_service.py` | E402 | 1 | 29 |
| `tests/test_panel_source_mutation_service.py` | E402 | 1 | 43 |
| `tests/test_panel_source_service.py` | E402 | 1 | 37 |
| `tests/test_panel_task_seed_answer_service.py` | E402 | 1 | 46 |
| `tests/test_panel_train_pipeline_service.py` | E402 | 2 | 29, 769 |
| `tests/test_panel_train_preflight_service.py` | E402 | 2 | 21, 301 |
| `tests/test_panel_voice_blend_service.py` | E402 | 1 | 39 |
| `tests/test_panel_voice_file_service.py` | E402 | 1 | 38 |
| `tests/test_panel_voice_meta_service.py` | E402 | 2 | 30, 464 |
| `tests/test_prompt_pack.py` | E402 | 1 | 16 |
| `tests/test_prompt_pack_structure.py` | E402 | 1 | 30 |
| `tests/test_prompt_stack_bundle.py` | E402 | 3 | 14, 15, 25 |
| `tests/test_prompt_stack_compose.py` | E402 | 2 | 14, 26 |
| `tests/test_prompt_stack_data.py` | E402 | 1 | 25 |
| `tests/test_prompt_stack_turn.py` | E402 | 2 | 17, 18 |
| `tests/test_rag_gate.py` | E402 | 1 | 9 |
| `tests/test_rag_inject.py` | E402 | 2 | 13, 14 |
| `tests/test_rag_memory.py` | E402 | 2 | 17, 18 |
| `tests/test_rag_world.py` | E402 | 1 | 16 |
| `tests/test_tool_e2e_fake_weather.py` | E402 | 6 | 18, 19, 20, 21, 22, 23 |
| `tests/test_tool_executor_guards.py` | E402 | 4 | 16, 17, 18, 19 |
| `tests/test_tool_gate.py` | E402 | 1 | 18 |
| `tests/test_tool_guard.py` | E402 | 1 | 13 |
| `tests/test_tool_scopes.py` | E402 | 1 | 11 |
## 收尾后：`ruff format --check .`
冻结：9 个待格式化判据文件（10 个中 `similarity.py` 原已符合），以及 `prompt_compose.py` / `prompt_turn.py`。其余 81 文件未纳入本轮核验与针对性变更，不整仓机械重排；建议按模块验证后分批处理。
- `evaluators/answer.py`
- `evaluators/constraints.py`
- `evaluators/gold.py`
- `evaluators/intake.py`
- `evaluators/otel.py`
- `evaluators/prompt_pack.py`
- `evaluators/rules.py`
- `evaluators/safety.py`
- `evaluators/segment.py`
- `evaluators/similarity.py`
- `prompt_stack/prompt_compose.py`
- `prompt_stack/prompt_turn.py`
- `scripts/eval_answer_score.py`
- `scripts/eval_synth_probe.py`
- `scripts/filler_build.py`
- `scripts/game_agent.py`
- `scripts/game_kb.py`
- `scripts/prompt_bundle_regression.py`
- `scripts/prompt_layer_report.py`
- `scripts/prompt_stack_healthcheck.py`
- `scripts/prompt_stack_smoke.py`
- `scripts/prompt_tail_ab.py`
- `scripts/rag_build.py`
- `scripts/rag_concurrency.py`
- `scripts/rag_eval.py`
- `scripts/rag_quality.py`
- `scripts/run_bench.py`
- `scripts/run_state.py`
- `tests/bridge_queue_check.py`
- `tests/test_agent_prefetch.py`
- `tests/test_bridge_intake_event.py`
- `tests/test_bridge_queue_cli.py`
- `tests/test_broadcast.py`
- `tests/test_danmaku_extract.py`
- `tests/test_danmaku_fit.py`
- `tests/test_live_pack.py`
- `tests/test_live_profile_bundle.py`
- `tests/test_live_program.py`
- `tests/test_moegirl_server.py`
- `tests/test_panel_bridge_config_service.py`
- `tests/test_panel_bridge_runtime_service.py`
- `tests/test_panel_chat_orchestration_service.py`
- `tests/test_panel_chat_service.py`
- `tests/test_panel_config_service.py`
- `tests/test_panel_desk_service.py`
- `tests/test_panel_full_check.py`
- `tests/test_panel_handler.py`
- `tests/test_panel_index_runtime_service.py`
- `tests/test_panel_index_synth_service.py`
- `tests/test_panel_infra_service.py`
- `tests/test_panel_json_io.py`
- `tests/test_panel_live_profile_lifecycle_service.py`
- `tests/test_panel_live_profile_query_service.py`
- `tests/test_panel_main.py`
- `tests/test_panel_model_lifecycle_service.py`
- `tests/test_panel_model_meta.py`
- `tests/test_panel_model_service.py`
- `tests/test_panel_modelfile_io.py`
- `tests/test_panel_modelfile_service.py`
- `tests/test_panel_ollama_runtime_service.py`
- `tests/test_panel_pack_broadcast_service.py`
- `tests/test_panel_persona_operations_service.py`
- `tests/test_panel_persona_service.py`
- `tests/test_panel_prompt_mutation_service.py`
- `tests/test_panel_server_runtime_service.py`
- `tests/test_panel_source_mutation_service.py`
- `tests/test_panel_source_service.py`
- `tests/test_panel_task_seed_answer_service.py`
- `tests/test_panel_train_pipeline_service.py`
- `tests/test_panel_train_preflight_service.py`
- `tests/test_panel_voice_blend_service.py`
- `tests/test_panel_voice_file_service.py`
- `tests/test_prompt_pack.py`
- `tests/test_prompt_pack_structure.py`
- `tests/test_prompt_stack_bundle.py`
- `tests/test_prompt_stack_compose.py`
- `tests/test_prompt_stack_turn.py`
- `tests/test_rag_activity.py`
- `tests/test_rag_gate.py`
- `tests/test_rag_inject.py`
- `tests/test_rag_memory.py`
- `tests/test_rag_world.py`
- `tests/test_tool_e2e_fake_weather.py`
- `tests/test_tool_entity.py`
- `tests/test_tool_executor_guards.py`
- `tests/test_tool_filler.py`
- `tests/test_tool_gate.py`
- `tests/test_tool_guard.py`
- `tests/test_tool_prefetch.py`
- `tests/test_tool_scopes.py`
- `tests/test_tool_small_llm.py`
- `upgrade_codes/from_version/v_1_1_1.py`
