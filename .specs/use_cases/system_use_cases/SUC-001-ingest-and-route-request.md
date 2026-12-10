# SUC-001: Ingest and Route Chat-Completion Request

- **Traces to:** BUC-001, REQ-1, REQ-2, REQ-3, REQ-15, REQ-16, REQ-22
- **Entities:** `HarnessConfig`, `AdapterBucket`, `BaseModelProfile`, `OracleModelPolicy`
- **Operations:** `HarnessConfig.resolve(headers, path)`, `AdapterBucket.classify(payload, harness_id)`, `ProxyRouter.dispatch(bucket, payload)`

## Preconditions
- Proxy HTTP server is running and `HarnessConfig` records are loaded.

## Main Success Scenario
1. Proxy receives `POST /v1/chat/completions` (or `/h/{harness_id}/v1/chat/completions`) with JSON payload.
2. `HarnessConfig.resolve` identifies the originating `harness_id` (`harness`, `opencode`, `pi`, or optional `hermes` if `enabled = true`).
3. `AdapterBucket.classify` assigns the request to exactly one `bucket_id` using explicit metadata/header or deterministic bucket rules scoped to `harness_id`.
4. Proxy inspects `AdapterBucket.status`:
   - If `active` and `current_gguf_path` is set: `ProxyRouter.dispatch` selects the local GGUF server (`llama-server` / `ollama`) with `BaseModelProfile.gguf_file` (`Qwopus3.5-4B-v3-MTP-Q4_K_M.gguf` or `Kestrel-4B-Coder-Q4_K_M.gguf`) and `AdapterBucket.current_gguf_path`.
   - If `shadow` or `oracle_only`: `ProxyRouter.dispatch` selects OpenRouter with `AdapterBucket.oracle_model_id`.
5. Proxy forwards the request to the selected upstream target and hands the response stream/body to `SUC-002`.

## Alternative & Error Flows
- **E1 (Unknown or disabled harness):** Return `400 Bad Request` (or `403` if disabled optional harness) without forwarding upstream.
- **E2 (Local server unreachable on `active` bucket):** Fail over to `AdapterBucket.oracle_model_id` (if fallback enabled) and record `provider = 'openrouter'`, or return `503 Service Unavailable`.
