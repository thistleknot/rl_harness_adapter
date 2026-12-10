# Traceability: REQ → BUC → SUC → Entity → Code → Test

- **Traces to:** REQ-1..REQ-22 (`requirements.db`), BUC-001..004, SUC-001..006, `entity_model.md`
- **Test column rule:** a test is named only if its body asserts the behavior. `none` means no dedicated test exists; the gap is an OPEN task in `tasks/tasks.md`.
- Test file prefix: `tests/test_proxy_and_traces.py` = **P**, `tests/test_opencode_plugin.py` = **O**.

| REQ | BUC | SUC | Entity | Code | Test |
|---|---|---|---|---|---|
| 1 | BUC-001 | SUC-001 | AdapterBucket, Trajectory | `proxy.py` `_handle_chat`, `classify_bucket_name`; `store.py` `get_bucket_route` | P `test_seeded_models_and_harnesses` (route lookup only); routing dispatch: none (T-TEST-ROUTE) |
| 2 | BUC-001 | SUC-001 | AdapterBucket, OracleModelPolicy | `proxy.py` `_handle_chat` (`use_local` false → OpenRouter) | P `test_req2_non_active_bucket_served_by_openrouter_oracle` |
| 3 | BUC-001 | SUC-001 | AdapterBucket, BaseModelProfile | `proxy.py` `_handle_chat` (`use_local` → `route.gguf_ref`) | P `test_seeded_models_and_harnesses` (gguf_ref per bucket); dispatch: none |
| 4 | BUC-001 | SUC-002 | Trajectory | `proxy.py` `assemble_sse_chunks`, `_stream_and_log` | P `test_sse_assembly` (assembly only; T-TEST-STREAM) |
| 5 | BUC-001 | SUC-002 | Trajectory | `store.py` `insert_trajectory` | P `test_proxy_outcome_and_filtering` |
| 6 | BUC-002 | SUC-003 | Trajectory | `proxy.py` `post_outcome`; `store.py` `record_outcome`; plugin `rl-proxy-outcomes.js` | P `test_proxy_outcome_and_filtering`; O `test_plugin_posts_outcome_to_live_proxy`, `test_plugin_syntax_and_classify_battery` |
| 7 | BUC-002, BUC-003 | SUC-003, SUC-004 | Trajectory | `consolidator.py` `sample_training_batch`; `trace_filter.py` `validate_tool_calls` | P `test_proxy_outcome_and_filtering` (invalid and unverified excluded); P `test_reasoning_trace_extraction_and_validation` |
| 8 | BUC-003 | SUC-004 | ConsolidationRun | `consolidator.py` `system_is_idle`, `consolidate_once` | P `test_consolidation_promote_and_rollback` (idle window 0.0 only) |
| 9 | BUC-003 | SUC-004 | ConsolidationRun | `consolidator.py` `sample_training_batch` (replay), `trainer.py` `run_qlora_kl_training` | P `test_information_theoretic_rank_selection` (rank only); KL and replay mix: none |
| 10 | BUC-004 | SUC-005 | EvalSliceItem | `evaluator.py` `evaluate_held_out_parity` | P `test_proxy_outcome_and_filtering` (parity 1.0 on one item) |
| 11 | BUC-004 | SUC-006 | AdapterBucket, ConsolidationRun | `consolidator.py` `consolidate_once` (`discarded_regression`) | P `test_req11_regressing_candidate_discarded_and_current_adapter_kept` |
| 12 | BUC-004 | SUC-006 | AdapterBucket | `consolidator.py` `consolidate_once` (`new_status`) | P `test_consolidation_promote_and_rollback` (route.status == active) |
| 13 | BUC-004 | SUC-006 | AdapterBucket | `consolidator.py` `atomic_write_manifest_pointer` | P `test_req13_adapter_pointer_swap_is_atomic` |
| 14 | BUC-003, BUC-004 | SUC-004, SUC-006 | ConsolidationRun | `consolidator.py` `consolidate_once` (stop/start inference, `failed` status) | P `test_consolidation_promote_and_rollback` (stop then start on success); failure path: none (T-TEST-REGRESS) |
| 15 | BUC-001 | SUC-001 | HarnessConfig | `proxy.py` `chat_completions`, `harness_chat_completions` | P `test_seeded_models_and_harnesses` (4 harnesses seeded) |
| 16 | BUC-001 | SUC-001 | HarnessConfig, Trajectory | `proxy.py` `_handle_chat` (path harness, `x-session-id`) | O `test_chat_headers_hook_sets_session_id` (session header only); harness tag: none |
| 17 | BUC-003 | SUC-004 | AdapterBucket | `consolidator.py` `consolidate_once` (per-bucket batches) | P `test_req17_one_adapter_per_harness_never_blends_batches` |
| 18 | BUC-002 | SUC-003 | HarnessConfig | `store.py` `seed_defaults`, `get_harness` | P `test_seeded_models_and_harnesses` (harness rows exist) |
| 19 | BUC-002 | SUC-002 | Trajectory, EvalSliceItem | `trace_filter.py` `validate_tool_calls` | P `test_reasoning_trace_extraction_and_validation` |
| 20 | BUC-004 | SUC-005 | EvalSliceItem | `evaluator.py` `evaluate_held_out_parity` | P `test_proxy_outcome_and_filtering` |
| 21 | BUC-002, BUC-003 | SUC-002, SUC-004 | OracleModelPolicy, Trajectory | `proxy.py` `_handle_chat` (`terms_eligible = route.allows_output_training`) | P `test_req21_training_restricted_oracle_never_enters_a_batch` |
| 22 | BUC-001 | SUC-001 | HarnessConfig | `store.py` `seed_defaults` (hermes) | P `test_seeded_models_and_harnesses` |

**Coverage count:** 22 requirements traced, all 22 with at least a partial unit test (REQ-2, 11, 13, 17, 21 added 2026-12-09, Milestone 3). None is confirmed fully covered clause by clause. Gaps are the OPEN tasks in `tasks/tasks.md`.
