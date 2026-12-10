# DEC-001: Dual 4B Base Models and Windows GGUF Serving Stack

- **Date:** 2026-12-09
- **Stage:** Stage 1/2 (Intake & Architecture)
- **Status:** Accepted
- **Traces to:** REQ-3, REQ-8, REQ-9, REQ-13, REQ-14, REQ-17, D6, D7, D10

## Context
`premises.md` assumed `Qwen/Qwen3.5-4B-Instruct` served via `vLLM` on Linux (`systemd`, POSIX `symlink.replace`). The target host is Windows 11 with a `Quadro RTX 5000 with Max-Q Design` (16 GiB VRAM, Turing, no native `bf16`), and the operator selected two specific 4B Qwen3.5-family GGUF models:
1. `hf.co/Jackrong/Qwopus3.5-4B-v3-MTP-GGUF:Qwopus3.5-4B-v3-MTP-Q4_K_M.gguf` (reasoning / tool orchestration)
2. `hf.co/Jackrong/Kestrel-4B-Coder-GGUF:Kestrel-4B-Coder-Q4_K_M.gguf` (coding)

## Decision
1. **Per-Bucket Base Model Binding:** Each `AdapterBucket` declares its `base_model_id` (HF repo for QLoRA training) and `gguf_model_ref` (`Q4_K_M.gguf` for local serving), rather than assuming a single global base model. Default mapping: `tool_orch` -> `Qwopus3.5-4B-v3-MTP`, `coder` -> `Kestrel-4B-Coder`.
2. **Training/Serving Format Split:** QLoRA training runs offline during idle windows in PyTorch/PEFT (4-bit `nf4` base, `fp16` compute on Turing) against the HF safetensors base weights. Trained LoRA adapters are converted to GGUF LoRA format and served locally via `llama-server` / `ollama` on Windows.
3. **Atomic Swap on Windows:** Adapter promotion updates a versioned pointer / manifest entry and reloads `llama-server` (or swaps adapter slot), avoiding POSIX-only `symlink.replace` assumptions.

## Alternatives Considered
- **vLLM on WSL2:** Adds WSL2 GPU passthrough overhead and memory fragmentation on a 16 GiB card; rejected as default in favor of native Windows GGUF serving.
- **Single 4B kitchen-sink base model:** Rejected by operator in favor of specialized `Qwopus3.5-4B-v3-MTP` and `Kestrel-4B-Coder` bases.

## Consequences
- Every candidate adapter must pass the parity gate **after** GGUF conversion (measuring the exact served artifact, mitigating D10).
- The entity model must include `BaseModelProfile` so buckets and adapters trace to their exact base weights and GGUF artifact.
