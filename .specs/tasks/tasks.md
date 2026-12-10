# Tasks: RL Harness Proxy

- **Traces to:** REQ-1..REQ-22, SUC-001..SUC-006, DEC-001
- **Status:** Current disposition on top; DONE items are shipped code or artifacts verified by the commands in `validation.md`.

## OPEN

| Task | Files | Verify | Gap it closes |
|---|---|---|---|
| T-TEST-ROUTE: test live routing to oracle vs local by bucket status | `rl_harness_proxy/proxy.py`, `tests/test_proxy_and_traces.py` | `pytest -v` | REQ-1, REQ-2, REQ-3 have no dedicated test |
| T-TEST-STREAM: test an end-to-end streamed request logs one assembled trajectory | `rl_harness_proxy/proxy.py`, `tests/test_proxy_and_traces.py` | `pytest -v` | REQ-4 has only the chunk-assembly unit test |
| T-TEST-REGRESS: test regression discard and failure rollback paths of `consolidate_once` | `rl_harness_proxy/consolidator.py`, `tests/test_proxy_and_traces.py` | `pytest -v` | REQ-11, REQ-14 have no dedicated test |
| T-TEST-ATOMIC: test `atomic_write_manifest_pointer` leaves no partial pointer | `rl_harness_proxy/consolidator.py`, `tests/test_proxy_and_traces.py` | `pytest -v` | REQ-13 has no dedicated test |
| T-TEST-TERMS: test an oracle with `allows_output_training = false` is excluded from the batch | `rl_harness_proxy/store.py`, `tests/test_proxy_and_traces.py` | `pytest -v` | REQ-21 has no dedicated test |
| T-BIND-GENERATED: decide whether `ProxyStore` rows bind to `rl_harness_proxy.generated.model` classes | `rl_harness_proxy/store.py` | `pytest -v` | generated classes are structure only; no runtime code imports them yet |

## DONE

| Task | Files | Evidence |
|---|---|---|
| T-PLUGIN-HEADERS: opencode plugin sets `x-session-id` from `input.sessionID` in a `chat.headers` hook | `~/.config/opencode/plugins/rl-proxy-outcomes.js`, `tests/test_opencode_plugin.py` | `test_chat_headers_hook_sets_session_id` |
| T-STORIES: user stories for all 22 requirements | `.specs/reqs/user_stories.md` | 22 rows US-01..US-22 |
| T-RENDER: SVG from the hybrid diagram | `.specs/model/diagrams/hybrid-architecture.svg` | 3 lanes, 18 nodes, 23 edges parsed from the source |
| T-ECORE: Ecore model of the 7 entities with DEC-001 annotations | `.specs/model/ecore/rl_harness_proxy.ecore` | loads with `pyecore` |
| T-GENERATE: classes generated from the Ecore | `rl_harness_proxy/generated/model/` | `import rl_harness_proxy.generated` succeeds |
| T-TRACE: requirement-to-test trace | `.specs/validation/traceability.md` | 22 rows |
| T-VALIDATE: intent-to-objective matrix with observed output | `.specs/validation/validation.md` | pytest + verifier output |
| T-PROXY, T-STORE, T-TRACE-FILTER, T-CONSOLIDATE, T-EVAL, T-TRAIN: proxy runtime | `rl_harness_proxy/*.py` | `pytest -v` |
