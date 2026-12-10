# RL Harness Proxy

Windows-native OpenAI-compatible proxy that sits between coding harnesses (`opencode`, `~/.harness`, `pi`, optional `hermes`) and local 4B GGUF models (`Qwopus3.5-4B-v3-MTP-Q4_K_M.gguf`, `Kestrel-4B-Coder-Q4_K_M.gguf`) + an OpenRouter oracle, logging verified reasoning traces for idle QLoRA / Hybrid GRPO consolidation.

## Features

- **Multi-Harness Routing & SSE Streaming (`rl_harness_proxy/proxy.py`):** Serves `/v1/chat/completions` and `/h/{harness_id}/v1/chat/completions`, routes `shadow`/`oracle_only` buckets to OpenRouter and `active` buckets to local GGUF inference, and assembles streamed SSE `reasoning_content` + `tool_calls` + `usage`.
- **Autonomous `opencode` Plugin (`~/.config/opencode/plugins/rl-proxy-outcomes.js`):** Injects `x-session-id` via `chat.headers` and posts `verified_win` (`1` pass / `0` fail) to `POST /v1/outcomes` on `bash` test runs (`pytest`, `unittest`, `npm test`) with a 1500 ms non-blocking timeout.
- **Solid Reasoning-Trace Filtering (`rl_harness_proxy/trace_filter.py`):** Preserves `<think>...</think>` + `tool_calls`, rejects unclosed tags, runaway reasoning, degenerate loops, and undeclared/invalid tool schemas (`REQ-7`, `REQ-19`).
- **Hybrid Off-Policy + On-Policy GRPO & KL Anchor (`rl_harness_proxy/trainer.py`):** Supports assistant-only-masked QLoRA SFT and Hybrid GRPO (`compute_group_advantages`, clipped importance sampling, Schulman k3 reverse-KL via `model.disable_adapter()`, and hint-injected off-policy fallback for `0/G` groups per `docs/references/gemini.md`).
- **Information-Theoretic LoRA Rank Selection (`rl_harness_proxy/trainer.py`):** `measure_dataset_bits` + `estimate_min_lora_rank` select the minimum rank from dataset surprise in bits (`..\rl_v2\docs\references\rank.md`).
- **Conservative GPU VRAM Guard (`rl_harness_proxy/vram_guard.py`):** Targets `<= 6.0 GiB` process VRAM (`gradient_checkpointing` + completion-only logit slicing), enforces a `14.0 GiB` hard ceiling, and pauses `900s` (up to `3` attempts) if projected usage exceeds `16.0 GiB`.
- **PEFT -> GGUF LoRA Conversion (`rl_harness_proxy/gguf_lora.py`):** Converts trained PEFT adapters to `adapter.gguf` using the local Hugging Face cache (`HF_HUB_CACHE`) and vendored `llama.cpp` converter for serving via `llama-server --lora`.
- **Cross-Harness Off-Policy Log Translators (`rl_harness_proxy/agy_importer.py`):** Supports off-policy learning from external conversation logs with verifiers. Translates Antigravity (`agy` `transcript.jsonl`) tool calls (`read_file`, `write_file`, `edit_file`, `run_command`, `grep_search`, `find_by_name`) into `opencode`-schema trajectories; designed with per-harness adapters so `codex` and `claude` log translators plug into the same `ProxyStore` + verifier pipeline.
- **KISS Asymmetrical Rollout Credit (`rl_harness_proxy/trace_filter.py`):** `slice_rollout_at_first_failure` truncates failed multi-turn rollouts at the first failing turn (discarding post-failure noise) and masks valid earlier turns (`loss_weight = 0.0`, or optional `gamma` decay) so earlier good volleys are not penalized.
- **Leak-Free Parity Gate & Atomic Swap (`rl_harness_proxy/evaluator.py`, `consolidator.py`):** Evaluates on pinned `eval_slice_items` (`is_held_out = 1`, `trained_on = 0`), discards regressing candidates, and promotes `shadow` -> `active` at `parity_thresh`.

## References & Credits

Built on the **Hugging Face Harness Adapters** methodology:
- [Harness Adapters](https://huggingface.co/blog/harness-hub/harness-adapters) (`harness-hub/harness-adapters` — `Repo2RLEnvs`, `safeagents`, per-harness LoRAs)
- [Harness Adapters at Scale](https://huggingface.co/blog/harness-adapters-at-scale) (`AsyncGRPOTrainer`, cross-harness super-adapters)
- [Harness Adapters for All](https://huggingface.co/blog/harness-adapters-for-all) (task-difficulty qualification, token-efficiency gains)

## How to Run (Windows Python 3.10)

Always use `C:\Users\user\py310\Scripts\python.exe` explicitly:

```powershell
# 1. Run all unit & integration tests
C:\Users\user\py310\Scripts\python.exe -m pytest -v

# 2. Verify SDD/sw-design deliverables manifest
C:\Users\user\py310\Scripts\python.exe C:\Users\user\.agents\skills\sw-design\scripts\verify_deliverables.py .

# 3. Start the proxy server (default 127.0.0.1:4010)
C:\Users\user\py310\Scripts\python.exe -m rl_harness_proxy.cli serve --port 4010

# 4. Check trajectory counts, bucket status, and GPU VRAM
C:\Users\user\py310\Scripts\python.exe -m rl_harness_proxy.cli status

# 5. Import Antigravity transcript.jsonl into opencode:tool_orch
C:\Users\user\py310\Scripts\python.exe -m rl_harness_proxy.cli import-agy path\to\transcript.jsonl

# 6. Run real Hybrid GRPO + GGUF LoRA before/after parity evaluation
C:\Users\user\py310\Scripts\python.exe scripts/run_hybrid_grpo_parity.py
```

## Autonomous `opencode` Setup

1. Start the proxy: `C:\Users\user\py310\Scripts\python.exe -m rl_harness_proxy.cli serve --port 4010`
2. Ensure `provider["rl-proxy"]` is in `~\.config\opencode\opencode.json` (pointing `baseURL` to `http://127.0.0.1:4010/h/opencode/v1`) and `~\.config\opencode\plugins\rl-proxy-outcomes.js` is present.
3. Run `opencode` against `rl-proxy/qwopus35-4b-v3-mtp` or `rl-proxy/kestrel-4b-coder`.

## Observed Parity Results (`Kestrel-4B-Coder-Q4_K_M.gguf`)
- Pure SFT (12 rows, 6 held-out): `0.8333 -> 0.8333` (`delta = +0.0000`).
- Hybrid Off-Policy + On-Policy GRPO (`G=3`, Schulman k3 KL, 12 held-out): **`0.6667 -> 0.7500` (`delta = +0.0833`)** on `llama-server --lora`.
