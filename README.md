# RL Harness Adapter

A Windows-native OpenAI-compatible inference proxy and wake/sleep RL pipeline that adapts local GGUF / HuggingFace models (e.g., **Qwopus3.5-4B-v3-MTP**, **Kestrel-4B-Coder**, or any model you pass in) to your coding harnesses (`opencode`, `pi`, `hermes`, `~/.harness`).

```mermaid
flowchart LR
    H["Harnesses (opencode, pi, hermes)"] --> P["rl-proxy (:4010)"]
    P -->|shadow / oracle_only| OR["Oracle (OpenRouter / LiteLLM / Custom OpenAI API)"]
    P -->|active| LS["Local Server (llama-server --lora or Ollama base)"]
    P -.-> DB[("SQLite Trajectory Store")]
    LOGS["Offline Logs (agy / codex / claude)"] -->|import + verify| DB
    H -->|POST /v1/outcomes| DB
    DB -->|idle + <=6GB VRAM| TR["Hybrid GRPO / DPO / KTO + KL"]
    TR -->|PEFT -> GGUF| EV["Held-Out Parity Gate"]
    EV -->|promote| LS
```

## Quickstart (Windows Python 3.10)

### 1. Verify Installation
```powershell
C:\Users\user\py310\Scripts\python.exe -m pytest -v
```

### 2. Start the Proxy (Pick Your Local + Off-Policy Mode)

**Option A — LiteLLM-hosted (or any OpenAI-compatible) Oracle + Local `llama-server` (supports LoRA):**
```powershell
# 1. Start llama-server with your base GGUF (example uses Kestrel-4B-Coder; pass any GGUF + optional --lora adapter.gguf)
C:\Users\user\llama.cpp-bin\llama-server.exe -m path\to\your-model.gguf --port 18089 -ngl 99 -c 8192 --jinja

# 2. Start rl-proxy pointing local -> llama-server and oracle -> LiteLLM (or any OpenAI-compatible endpoint)
$env:LITELLM_API_KEY = "sk-..."
C:\Users\user\py310\Scripts\python.exe -m rl_harness_proxy.cli serve --port 4010 `
  --local-url http://127.0.0.1:18089/v1/chat/completions `
  --oracle-url http://127.0.0.1:4000/v1/chat/completions `
  --oracle-model party-oracle `
  --oracle-api-key-env LITELLM_API_KEY
```

**Option B — Default OpenRouter Oracle + Local Ollama (base GGUF only, no LoRA hot-swap):**
```powershell
# Uses OPENROUTER_API_KEY and http://127.0.0.1:11434/v1/chat/completions by default
C:\Users\user\py310\Scripts\python.exe -m rl_harness_proxy.cli serve --port 4010
```
> **Note on Ollama vs. `llama-server`:** Ollama `0.40.21` dropped `ADAPTER` support in `Modelfile`. Use **Ollama** for base-model serving or **llama-server (`--lora`)** to serve trained `adapter.gguf` checkpoints.

**Option C — Offline Conversation Logs (No Live Oracle Endpoint Needed):**
```powershell
# Import verified Antigravity (agy) transcript.jsonl turns (codex/claude adapters follow the same schema)
C:\Users\user\py310\Scripts\python.exe -m rl_harness_proxy.cli import-agy path\to\transcript.jsonl
```

### 3. Connect Your Harness
- **`opencode` & `pi`:** Managed via `~/.harness/adapter.py --target opencode` and `--target pi` (projects `rl-proxy-outcomes.js` / `rl-proxy-outcomes.ts` and registers `rl-proxy` at `http://127.0.0.1:4010/h/opencode/v1`).
- **`hermes`:** Point `hermes chat --base-url http://127.0.0.1:4010/h/hermes/v1 --api-key local-proxy`.

### 4. Inspect Status, Schedule Background `agy` Consolidation & Run Parity Eval
```powershell
C:\Users\user\py310\Scripts\python.exe -m rl_harness_proxy.cli status
C:\Users\user\py310\Scripts\python.exe -m rl_harness_proxy.cli agy-sweep --dry-run
C:\Users\user\py310\Scripts\python.exe -m rl_harness_proxy.cli install-task --interval-minutes 15
C:\Users\user\py310\Scripts\python.exe scripts/run_hybrid_grpo_parity.py
```

## Features

| Capability | What It Does | Module |
|---|---|---|
| **Multi-Harness Routing & SSE** | Routes per-bucket traffic (`shadow` -> OpenAI-compatible oracle, `active` -> local GGUF) and logs assembled streamed `reasoning_content` + `tool_calls`. | [proxy.py](rl_harness_proxy/proxy.py) |
| **Autonomous Harness Plugins** | Projects outcome hooks into `opencode` (`rl-proxy-outcomes.js`) and `pi` (`rl-proxy-outcomes.ts`) via `~/.harness/adapter.py`. | [integrations/](integrations/) |
| **Reasoning, SafeAgents & Image Filtering** | Preserves `<think>` + `tool_calls`, blocks reward hacking (`access.test_path`, `tamper.tokens`, `test_runner_patch`, `verifier_path_ref`), truncates failed rollouts at first error, and normalizes `image_url` inputs. | [trace_filter.py](rl_harness_proxy/trace_filter.py), [safeagents.py](rl_harness_proxy/safeagents.py) |
| **Repo2RL Task Synthesis & Tool Bonus** | Extracts verifiable `(prompt, verifier_cmd)` RL tasks from session logs, filters for mixed-difficulty groups (`0 < pass_rate < 1`), and scores `1.0 + 0.1 * clip(1 - n_calls/30, 0, 1)`. | [repo2rl.py](rl_harness_proxy/repo2rl.py), [safeagents.py](rl_harness_proxy/safeagents.py) |
| **Off-Policy & Hybrid RL** | Supports Hybrid Off/On-Policy GRPO (Schulman k3 KL), Offline DPO, Zero-Rollout KTO, and Organic `(y_w, y_l)` session pairing. | [trainer.py](rl_harness_proxy/trainer.py) |
| **Cross-Harness Log Translators** | Imports external conversation logs with verifiers (`agy`, `claude`, and `codex` translators implemented in `agy_importer.py` & `log_translators.py`). | [agy_importer.py](rl_harness_proxy/agy_importer.py), [log_translators.py](rl_harness_proxy/log_translators.py) |
| **Auto-Rank & <=6 GB VRAM / CPU Fallback** | Selects minimum LoRA rank from dataset surprise in bits (`rank.md`), refuses GPU if `> 4 GB` VRAM is preloaded (`select_training_device` falls back to CPU), targets `<= 6 GB` (`14 GB` ceiling, `900s x 3` retry). | [vram_guard.py](rl_harness_proxy/vram_guard.py) |
| **GGUF Export & Parity Gate** | Converts PEFT LoRA to `adapter.gguf` for `llama-server --lora` and promotes only on leak-free held-out parity. | [gguf_lora.py](rl_harness_proxy/gguf_lora.py), [evaluator.py](rl_harness_proxy/evaluator.py) |

## Improving adapters and harnesses from evidence

Use verified trajectory evidence to identify a specific failure, then choose one
candidate change: adapter training, a harness instruction or skill, or the
improvement procedure itself. Keep the base model, harness revision, bucket,
verifier and evaluation inputs fixed when comparing candidates; test combined
changes separately. Record the trace and outcome source, proposed mechanism,
expected benefit and regression, falsifier, and rollback before running.

Check the verifier with known passes, failures, and indeterminate cases before
using its outcomes as training or evaluation evidence. Reserve independent
evaluation items from training and candidate selection; freeze the candidate
and evaluator before the final check. Compare the incumbent and candidate on
matched inputs and budgets, and report correctness, tool validity, cost and
latency by bucket alongside sample size and uncertainty. Preserve rejected
candidates and their evidence to avoid repeating failed changes. Treat a
retrieved skill's activation and its observed effect as separate checks.

The current parity function measures agreement with the oracle outcome and
tool validity; matching a failed oracle outcome also counts as agreement. It
does not by itself establish task success, independent verifier calibration,
statistical significance, or generalization. The consolidation path uses its
configured threshold and regression margin for automatic routing; the above
evidence practices are operator procedures, not additional automated gates.
See `.specs/validation/validation.md` for the recorded scope of prior checks.
The shared harness RSI runner and its separate acceptance gate are documented
in `~/.harness/docs/playbooks/memory-and-harness-integration.md`.

## Example Parity Results (`Kestrel-4B-Coder-Q4_K_M.gguf`)

| Method | Held-Out Slice | Before | After | Delta |
|---|---|---|---|---|
| Pure QLoRA SFT | 6 items | `0.8333` | `0.8333` | `+0.0000` |
| **Hybrid Off/On-Policy GRPO + k3 KL** | 12 items | `0.6667` | **`0.7500`** | **`+0.0833`** |

## Differences vs. Upstream HF `trl-recipes` & What We Patched

This project adapts [trl-lib/trl-recipes](https://huggingface.co/spaces/trl-lib/trl-recipes) (`guides/multi-harness-rl`) and [harness-hub/harness-adapters](https://huggingface.co/datasets/harness-hub/harness-adapters) for single-GPU Windows workstations:

| Dimension | Upstream HF `trl-recipes` | `rl_harness_adapter` (Local Windows) |
|---|---|---|
| **Runtime & OS** | Linux + `2x H200` HF Jobs + Docker/Harbor | Windows 11 + single 16 GB GPU (`<= 6 GB` training budget, `> 4 GB` preloaded VRAM gate, `900s x 3` retry) |
| **Inference Serving** | `vLLM` (`--enable-lora`) | `llama-server --lora` (`adapter.gguf` via vendored `convert_lora_to_gguf.py`) or Ollama base GGUF |
| **Training Signal** | Online-only `AsyncGRPOTrainer` | Hybrid Off/On-Policy GRPO (Schulman k3 KL + hint-injected `0/G` fallback), Offline DPO, Zero-Rollout KTO, and Organic `(y_w, y_l)` pairs |
| **Log Ingestion & Credit** | Harbor sandbox rollouts | Live `opencode`/`pi`/`hermes` proxy + `agy` (`USER_INPUT`/`PLANNER_RESPONSE`) / `codex` / `claude` translators + `slice_rollout_at_first_failure` |
| **Incorporated HF Findings** | `safeagents`, `Repo2RLEnvs`, tool-call bonus, mixed-difficulty filter | All 4 ported locally (`safeagents.py`, `repo2rl.py`, `1.0 + 0.1*clip(1 - n_calls/30, 0, 1)`, `0 < pass_rate < 1`) |
| **Background Automation** | Manual HF Jobs launch | Windows Task Scheduler (`agy-sweep` + `install-task`) sifting `agy` logs until parity |

## Credits & References

Built on the **Hugging Face Harness Adapters** ecosystem:
- [trl-lib/trl-recipes](https://huggingface.co/spaces/trl-lib/trl-recipes) (HF Space — `multi-harness-rl` & `openenv-coding-tasks` recipes)
- [harness-hub/harness-adapters](https://huggingface.co/datasets/harness-hub/harness-adapters) & [hf.co/harness-hub](https://huggingface.co/harness-hub)
- [Harness Adapters](https://huggingface.co/blog/harness-hub/harness-adapters) (`Repo2RLEnvs`, `safeagents`, per-harness LoRAs)
- [Harness Adapters at Scale](https://huggingface.co/blog/harness-adapters-at-scale) (`AsyncGRPOTrainer`, cross-harness super-adapters)
- [Harness Adapters for All](https://huggingface.co/blog/harness-adapters-for-all) (task-difficulty qualification, token efficiency)
