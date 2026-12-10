# RL Harness Adapter

A Windows-native OpenAI-compatible inference proxy and wake/sleep RL pipeline that adapts local 4B GGUF models (**Qwopus3.5-4B-v3-MTP** and **Kestrel-4B-Coder**) to your coding harnesses (`opencode`, `pi`, `hermes`, `~/.harness`).

```mermaid
flowchart LR
    H["Harnesses (opencode, pi, hermes)"] --> P["rl-proxy (:4010)"]
    P -->|shadow / oracle_only| OR["OpenRouter Oracle"]
    P -->|active| LS["llama-server --lora (Local 4B GGUF)"]
    P -.-> DB[("SQLite Trajectory Store")]
    H -->|POST /v1/outcomes| DB
    DB -->|idle + <=6GB VRAM| TR["Hybrid GRPO / DPO / KTO + KL"]
    TR -->|PEFT -> GGUF| EV["Held-Out Parity Gate"]
    EV -->|promote| LS
```

## Features

| Capability | What It Does | Module |
|---|---|---|
| **Multi-Harness Routing & SSE** | Routes per-bucket traffic (`shadow` -> OpenRouter, `active` -> local GGUF) and logs assembled streamed `reasoning_content` + `tool_calls`. | [proxy.py](rl_harness_proxy/proxy.py) |
| **Autonomous Harness Plugins** | Projects outcome hooks into `opencode` (`rl-proxy-outcomes.js`) and `pi` (`rl-proxy-outcomes.ts`) via `~/.harness/adapter.py`. | [integrations/](integrations/) |
| **Reasoning & Image-Safe Filtering** | Preserves `<think>` + `tool_calls`, rejects malformed schemas/loops, truncates failed multi-turn rollouts at first error (`slice_rollout_at_first_failure`), and normalizes multimodal `image_url` inputs. | [trace_filter.py](rl_harness_proxy/trace_filter.py) |
| **Off-Policy & Hybrid RL** | Supports Hybrid Off/On-Policy GRPO (Schulman k3 KL), Offline DPO, Zero-Rollout KTO, and Organic `(y_w, y_l)` session pairing. | [trainer.py](rl_harness_proxy/trainer.py) |
| **Cross-Harness Log Translators** | Imports external conversation logs with verifiers (`agy` implemented; extensible adapters for `codex` and `claude`). | [agy_importer.py](rl_harness_proxy/agy_importer.py) |
| **Auto-Rank & <=6 GB VRAM Guard** | Selects minimum LoRA rank from dataset surprise in bits (`rank.md`), targets `<= 6 GB` VRAM (`14 GB` ceiling, `900s x 3` retry on contention). | [vram_guard.py](rl_harness_proxy/vram_guard.py) |
| **GGUF Export & Parity Gate** | Converts PEFT LoRA to `adapter.gguf` for `llama-server --lora` and promotes only on leak-free held-out parity. | [gguf_lora.py](rl_harness_proxy/gguf_lora.py), [evaluator.py](rl_harness_proxy/evaluator.py) |

## Quick Start (Windows Python 3.10)

```powershell
# Run tests and verify SDD deliverables
C:\Users\user\py310\Scripts\python.exe -m pytest -v
C:\Users\user\py310\Scripts\python.exe C:\Users\user\.agents\skills\sw-design\scripts\verify_deliverables.py .

# Start the proxy and inspect status / GPU VRAM
C:\Users\user\py310\Scripts\python.exe -m rl_harness_proxy.cli serve --port 4010
C:\Users\user\py310\Scripts\python.exe -m rl_harness_proxy.cli status

# Import Antigravity logs or run Hybrid GRPO parity evaluation
C:\Users\user\py310\Scripts\python.exe -m rl_harness_proxy.cli import-agy path\to\transcript.jsonl
C:\Users\user\py310\Scripts\python.exe scripts/run_hybrid_grpo_parity.py
```

## Observed Parity Results (`Kestrel-4B-Coder-Q4_K_M.gguf`)

| Method | Held-Out Slice | Before | After | Delta |
|---|---|---|---|---|
| Pure QLoRA SFT | 6 items | `0.8333` | `0.8333` | `+0.0000` |
| **Hybrid Off/On-Policy GRPO + k3 KL** | 12 items | `0.6667` | **`0.7500`** | **`+0.0833`** |

## Credits & References

Built on the **Hugging Face Harness Adapters** methodology:
- [Harness Adapters](https://huggingface.co/blog/harness-hub/harness-adapters) (`Repo2RLEnvs`, `safeagents`, per-harness LoRAs)
- [Harness Adapters at Scale](https://huggingface.co/blog/harness-adapters-at-scale) (`AsyncGRPOTrainer`, cross-harness super-adapters)
- [Harness Adapters for All](https://huggingface.co/blog/harness-adapters-for-all) (task-difficulty qualification, token efficiency)
