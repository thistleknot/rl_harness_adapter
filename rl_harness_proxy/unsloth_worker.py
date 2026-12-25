"""Standalone Python 3.12 worker for Unsloth GGUF-native LoRA training.

Executed as a subprocess by rl_harness_proxy.trainer.run_unsloth_gguf_training
using the isolated `.venv_unsloth` environment (Python 3.12 + unsloth + gguf>=0.17.0).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unsloth GGUF-native LoRA worker")
    p.add_argument("--model-name", required=True, help="HF repo or local .gguf file path")
    p.add_argument("--train-jsonl", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--max-seq-length", type=int, default=1024)
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.13)
    p.add_argument("--lr-scheduler-type", default="cosine")
    p.add_argument("--offload-layers", default="auto")
    p.add_argument("--save-gguf-lora", default=None)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rows = [
        json.loads(line)
        for line in args.train_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"No training rows found in {args.train_jsonl}")

    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel

    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry_run_ok",
                    "unsloth_version": getattr(unsloth, "__version__", "unknown"),
                    "model_name": args.model_name,
                    "rows": len(rows),
                    "offload_layers": args.offload_layers,
                }
            )
        )
        return 0

    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    offload = None if str(args.offload_layers).lower() in ("none", "false", "") else args.offload_layers
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,
        offload_layers=offload,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=args.lora_r * 2,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
    )

    texts = [
        tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
        for r in rows
    ]
    ds = Dataset.from_dict({"text": texts})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=ds,
        args=SFTConfig(
            output_dir=str(args.output_dir / "checkpoints"),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            warmup_ratio=args.warmup_ratio,
            lr_scheduler_type=args.lr_scheduler_type,
            logging_steps=1,
            save_strategy="no",
            dataset_text_field="text",
            max_length=args.max_seq_length,
        ),
    )
    trainer.train()

    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    if args.save_gguf_lora:
        model.save_pretrained_gguf(args.save_gguf_lora, tokenizer, quantization_method="q8_0")
    print(json.dumps({"status": "trained_unsloth", "output_dir": str(args.output_dir), "rows": len(rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
