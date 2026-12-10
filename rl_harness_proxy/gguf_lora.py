"""PEFT LoRA directory -> GGUF LoRA adapter (SUC-005 convert step).

Spec: .specs/reqs/interpretations.md 2026-12-09 (PEFT LoRA converted to GGUF LoRA for
GGUF serving); .specs/reqs/premise-review.md D10. Task: Milestone 3.

Pipeline
| Stage    | Mechanism                                                                  | Tag         |
|----------|----------------------------------------------------------------------------|-------------|
| VALIDATE | adapter_config.json + adapter_model.safetensors exist                      | [mandatory] |
| CONVERT  | run vendored llama.cpp convert_lora_to_gguf.py in a subprocess             | [mandatory] |
| VERIFY   | output starts with GGUF magic and is non-empty                             | [contract]  |

Guards
R1: WHEN the PEFT directory lacks either input file THEN raise FileNotFoundError.
R2: IF the converter exits non-zero THEN raise RuntimeError carrying its stderr tail.
R3: The result file always begins with the b"GGUF" magic and is > 0 bytes.

CLOSED: the pip `gguf` 0.16.2 package cannot do this alone. Its MODEL_ARCH has no QWEN35,
so a hand-written GGUFWriter mapping would not know the Qwen3.5 hybrid tensor names.
The converter is vendored at vendor/llama_cpp (see VERSION.txt for the commit) and run
with the vendored gguf-py on PYTHONPATH.

Preconditions: C:\\Users\\user\\py310 has torch, transformers, safetensors, numpy; the base
model's config.json is reachable (local --base dir or Hugging Face hub).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

VENDOR_DIR = Path(__file__).resolve().parents[1] / "vendor" / "llama_cpp"
GGUF_MAGIC = b"GGUF"


def convert_peft_to_gguf_lora(
    peft_dir: str | Path,
    base_model_id: str,
    out_path: str | Path,
    *,
    outtype: str = "f16",
) -> Path:
    """Convert a PEFT LoRA directory to a GGUF LoRA adapter file.

    Args:
        peft_dir: directory with adapter_config.json and adapter_model.safetensors.
        base_model_id: Hugging Face repo id of the base the adapter was trained on
            (only its config is fetched, no weights).
        out_path: destination .gguf file.
        outtype: f32, f16, bf16 or q8_0.

    Returns:
        The resolved out_path.

    Require: peft_dir holds both adapter files (R1).
    Guarantee: returned file exists, is non-empty and starts with GGUF magic (R3).
    Failure modes: converter failure (R2); missing base config on the hub.
    """
    peft = Path(peft_dir)
    out = Path(out_path)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if not (peft / name).is_file():
            raise FileNotFoundError(f"{peft / name} missing")
    out.parent.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(VENDOR_DIR / "gguf-py") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    local_base: str | None = None
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        hub_root = Path(HF_HUB_CACHE)
    except Exception:
        hub_root = Path.home() / ".cache" / "huggingface" / "hub"
    cache_dir = hub_root / f"models--{base_model_id.replace('/', '--')}" / "snapshots"
    if cache_dir.is_dir():
        for snap in sorted(cache_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if (snap / "config.json").is_file():
                local_base = str(snap)
                break

    cmd = [
        sys.executable, str(VENDOR_DIR / "convert_lora_to_gguf.py"),
        str(peft), "--outfile", str(out), "--outtype", outtype,
    ]
    if local_base:
        cmd += ["--base", local_base]
    else:
        cmd += ["--base-model-id", base_model_id]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"convert_lora_to_gguf failed ({proc.returncode}): {proc.stderr[-2000:]}")

    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError(f"converter produced no output at {out}")
    with out.open("rb") as f:
        if f.read(4) != GGUF_MAGIC:
            raise RuntimeError(f"{out} lacks GGUF magic")
    return out
