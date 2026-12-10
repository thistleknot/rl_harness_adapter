# SUC-002: Stream Response and Log Trajectory

- **Traces to:** BUC-001, REQ-4, REQ-5, REQ-7, REQ-19, REQ-21
- **Entities:** `Trajectory`, `HarnessConfig`, `OracleModelPolicy`
- **Operations:** `StreamForwarder.relay(upstream_resp)`, `ToolSchemaValidator.validate(request_tools, response_tool_calls, harness_config)`, `Trajectory.insert(...)`

## Preconditions
- `SUC-001` has opened an upstream HTTP request.

## Main Success Scenario
1. If `payload.stream == true`, `StreamForwarder.relay` yields raw SSE chunks to the harness immediately as they arrive and buffers delta content + `tool_calls` + `usage`.
2. If `payload.stream == false`, proxy reads the full JSON response body.
3. `ToolSchemaValidator.validate` verifies:
   - Every tool declared in the request is permitted by `HarnessConfig.declared_tools_json` (REQ-19).
   - Every emitted `tool_call` in the assistant response parses cleanly against its declared JSON schema (REQ-7).
4. Proxy checks `OracleModelPolicy.allows_output_training` (for `openrouter` responses) to set `terms_eligible` (REQ-21).
5. `Trajectory.insert` persists the turn with `session_id`, `harness_id`, `bucket_id`, `provider`, `model_used`, `messages_json`, `response_json`, `tokens_in`, `tokens_out`, `cost_usd`, `is_streamed`, `tool_valid`, `terms_eligible`, `verified_win = NULL`, `trained_on = false`, `is_held_out` (assigned by held-out sampler policy), and `created_at`.

## Alternative & Error Flows
- **E1 (Upstream error JSON or mid-stream abort):** Relay the upstream HTTP status/error to the harness without crashing on `choices[0]`; do not insert an incomplete trajectory as valid.
- **E2 (Undeclared tool schema):** Set `tool_valid = false` on the logged `Trajectory` so it is excluded from training (REQ-19).
