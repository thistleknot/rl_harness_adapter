# Validation: intent → objective → observed evidence

- **Traces to:** REQ-1..REQ-22, DEC-001, `traceability.md`
- **Objective (operator's words):** a single proxy endpoint that serves every harness from the oracle at first, learns from verified turns while idle, and cuts over to a local 4B adapter only when held-out parity says it is ready.
- **Evidence class rule:** "observed" means the command output below. Anything not in that output is listed as NOT TESTED.

## Intent-to-objective matrix

| Intent (upstream) | Objective check | Result |
|---|---|---|
| Every harness uses one endpoint (REQ-15, 22) | 4 harnesses seeded and retrievable | OBSERVED PASS (`test_seeded_models_and_harnesses`) |
| Local bucket serves the designated 4B GGUF (REQ-3, DEC-001) | `opencode:tool_orch` → Qwopus GGUF, `opencode:coder` → Kestrel GGUF | OBSERVED PASS (same test) |
| Only verified, schema-valid turns train (REQ-6, 7, 19) | invalid-tool and unverified rows excluded from batch | OBSERVED PASS (`test_proxy_outcome_and_filtering`, `test_reasoning_trace_extraction_and_validation`) |
| Outcome reaches the right trajectory from opencode (REQ-6, 16, 18) | plugin posts to a live uvicorn proxy; header hook stamps `x-session-id` | OBSERVED PASS (`test_plugin_posts_outcome_to_live_proxy`, `test_chat_headers_hook_sets_session_id`). The header hook is tested against the plugin only; a live `opencode` run was not performed. |
| Idle consolidation promotes a passing candidate (REQ-8, 12, 14) | stop → train → convert → eval → start; bucket becomes `active` | OBSERVED PASS (`test_consolidation_promote_and_rollback`, success path, fake train/convert/eval functions) |
| Held-out parity is scored (REQ-10, 20) | parity 1.0 on one pinned item | OBSERVED PASS (one item only) |
| Routing by bucket status to oracle or local (REQ-1, 2, 3) | live dispatch | NOT TESTED (T-TEST-ROUTE) |
| Streamed passthrough end to end (REQ-4) | live stream | NOT TESTED (only chunk assembly is tested) |
| Regressing candidate discarded; failed run restores inference (REQ-11, 14) | failure paths | NOT TESTED (T-TEST-REGRESS) |
| Atomic adapter swap (REQ-13) | no partial pointer | NOT TESTED (T-TEST-ATOMIC) |
| Oracle terms gate training (REQ-21) | `allows_output_training = false` excluded | NOT TESTED (T-TEST-TERMS) |
| Real QLoRA training, GGUF conversion, real parity | GPU run | NOT TESTED (all train/convert/eval in tests are injected fakes) |

## Observed output

Command: `C:\Users\user\py310\Scripts\python.exe -m pytest -v` (run 2026-12-09, after all edits to code and tests)

```
tests/test_opencode_plugin.py::test_plugin_syntax_and_classify_battery PASSED [  9%]
tests/test_opencode_plugin.py::test_plugin_posts_outcome_to_live_proxy PASSED [ 18%]
tests/test_opencode_plugin.py::test_chat_headers_hook_sets_session_id PASSED [ 27%]
tests/test_opencode_plugin.py::test_plugin_survives_proxy_down PASSED    [ 36%]
tests/test_opencode_plugin.py::test_opencode_config_has_rl_proxy_provider PASSED [ 45%]
tests/test_proxy_and_traces.py::test_seeded_models_and_harnesses PASSED  [ 54%]
tests/test_proxy_and_traces.py::test_reasoning_trace_extraction_and_validation PASSED [ 63%]
tests/test_proxy_and_traces.py::test_sse_assembly PASSED                 [ 72%]
tests/test_proxy_and_traces.py::test_proxy_outcome_and_filtering PASSED  [ 81%]
tests/test_proxy_and_traces.py::test_consolidation_promote_and_rollback PASSED [ 90%]
tests/test_proxy_and_traces.py::test_information_theoretic_rank_selection PASSED [100%]
======================= 11 passed, 2 warnings in 3.22s ========================
```

## Model and generation checks

| Check | Command | Observed |
|---|---|---|
| Ecore loads | `ResourceSet().get_resource(URI('.specs/model/ecore/rl_harness_proxy.ecore')).load()` | package `model`; 7 classes: BaseModelProfile, HarnessConfig, OracleModelPolicy, AdapterBucket, Trajectory, EvalSliceItem, ConsolidationRun; `decision` annotation (DEC-001) on the package, BaseModelProfile and AdapterBucket |
| Classes generated | `pyecoregen.exe -e .specs/model/ecore/rl_harness_proxy.ecore -o rl_harness_proxy/generated` | `rl_harness_proxy/generated/model/__init__.py`, `model.py` |
| Import | `python -c "import rl_harness_proxy.generated"` and `from rl_harness_proxy.generated.model import AdapterBucket` | succeeds; `AdapterBucket(bucket_id='a').bucket_id == 'a'` |
| SVG valid and complete | XML parse + node/edge count against the mermaid source | valid XML; 3 lanes, 18 nodes, 23 edges (source has 23) |

Defects: the SVG was not viewed as an image, so label overlap and curve crossings are unchecked. Operation coverage of the generated classes is not applicable (the Ecore has no operations).

Final integrity gate: `verify_deliverables.py .` output is recorded in the session report; this file cannot hash itself.
