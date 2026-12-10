# BUC-001: Route and Serve Harness Chat Completion

- **Traces to:** REQ-1, REQ-2, REQ-3, REQ-4, REQ-5, REQ-15, REQ-16, REQ-22
- **Primary Actor:** Supported Agent Harness (`~/.harness`, `opencode`, `pi`, optional `hermes`)
- **Secondary Actors:** OpenRouter Oracle, Local GGUF Inference Server
- **Trigger:** The harness sends an OpenAI-compatible `POST /v1/chat/completions` request to the proxy endpoint.

## Preconditions
- The proxy endpoint is listening on its configured local port.
- The harness is configured to point at the proxy's OpenAI-compatible base URL.

## Main Success Scenario
1. The harness submits a chat-completion request (with optional `stream: true`, declared tool schemas, and harness/session identifiers).
2. The proxy identifies the originating harness and assigns the request to exactly one bucket.
3. The proxy checks the bucket's adapter status:
   - If `active`, it routes the request to the local GGUF inference server with that bucket's active LoRA adapter and designated base model (`Qwopus3.5-4B-v3-MTP` or `Kestrel-4B-Coder`).
   - If `shadow` or `oracle_only`, it routes the request to the OpenRouter oracle model.
4. The upstream provider returns the completion (either as a single JSON payload or as an SSE stream).
5. The proxy delivers the completion (streaming chunks in real time when `stream: true`) back to the harness without requiring harness-specific client changes.
6. The proxy records the complete trajectory (harness ID, session ID, bucket, provider, model used, request messages, assembled response, token counts, cost, and tool-schema validity) in the trajectory store.

## Alternative Flows
- **A1 (Streamed response):** When `stream: true`, the proxy forwards SSE chunks as they arrive and assembles the full assistant message + tool calls after stream termination before writing the trajectory row.
- **A2 (Undeclared tool schema):** If the request carries a tool schema not declared for that harness, the proxy still serves the request but flags the trajectory as schema-invalid so it is excluded from training (REQ-19).
- **A3 (Local server unavailable on active bucket):** If the local inference server is stopped or unreachable, the proxy fails over to the OpenRouter oracle (or returns a clear upstream error if configured strict) and logs the fallback.

## Minimum Guarantees
- No harness request is silently dropped without an HTTP response or error.
- Every completed turn is logged with its originating harness and bucket, or the logging failure is recorded without corrupting existing trajectory rows.
