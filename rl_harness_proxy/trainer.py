"""QLoRA trainer with assistant-only loss masking and frozen-base KL anchor."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rl_harness_proxy.trace_filter import format_training_messages
from rl_harness_proxy.vram_guard import acquire_vram_budget, select_training_device

LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def build_training_records(
    rows: list[dict[str, Any]],
    *,
    require_reasoning: bool = False,
    tools: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Convert eligible trajectory rows into normalized chat training records.

    tools: optional full tool schemas rendered into the chat template at train time so the
    training prompt matches the prompt the served model sees when `tools` is sent.
    """
    records: list[dict[str, Any]] = []
    for row in rows:
        msgs = format_training_messages(
            row["messages_json"],
            row["response_json"],
            require_reasoning=require_reasoning,
        )
        if msgs is not None:
            rec: dict[str, Any] = {"trajectory_id": row["id"], "messages": msgs}
            if tools:
                rec["tools"] = tools
            records.append(rec)
    return records


def export_batch_jsonl(
    rows: list[dict[str, Any]],
    out_path: str | Path,
    *,
    require_reasoning: bool = False,
    tools: list[dict[str, Any]] | None = None,
) -> int:
    """Write normalized training records to JSONL and return count written."""
    records = build_training_records(rows, require_reasoning=require_reasoning, tools=tools)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(records)


def estimate_min_lora_rank(
    dataset_bits: float,
    params_per_rank: int,
    *,
    bits_per_param: float = 1.35,
    allowed_ranks: tuple[int, ...] = (4, 8, 16, 32, 64, 128),
) -> int:
    """Information-theoretic minimum LoRA rank (per ..\\rl_v2\\docs\\references\\rank.md).

    Measures dataset surprise in bits under the base model and picks the smallest
    rank whose parameter budget * bits_per_param holds the dataset.
    """
    if dataset_bits <= 0 or params_per_rank <= 0:
        return allowed_ranks[0]
    needed_params = dataset_bits / bits_per_param
    for r in allowed_ranks:
        if r * params_per_rank >= needed_params:
            return r
    return allowed_ranks[-1]


def _template_messages(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return msgs with OpenAI string tool-call arguments parsed to dicts (HF templates iterate them)."""
    out: list[dict[str, Any]] = []
    for m in msgs:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = dict(tc["function"])
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"] or "{}")
                calls.append({**tc, "function": fn})
            m["tool_calls"] = calls
        out.append(m)
    return out


def _encode_example(tokenizer: Any, item: dict[str, Any], max_length: int) -> tuple[Any, Any, Any]:
    """Tokenize one record; labels are -100 on every prompt token (assistant-only loss)."""
    msgs = _template_messages(item["messages"])
    tools = item.get("tools")
    prompt_text = tokenizer.apply_chat_template(msgs[:-1], tools=tools, tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=False)
    prompt_ids = tokenizer(prompt_text, truncation=True, max_length=max_length, return_tensors="pt")["input_ids"]
    full_enc = tokenizer(full_text, truncation=True, max_length=max_length, return_tensors="pt")
    input_ids = full_enc["input_ids"]
    labels = input_ids.clone()
    labels[:, : min(prompt_ids.shape[1], labels.shape[1])] = -100
    return input_ids, full_enc["attention_mask"], labels


def _load_4bit_base(hf_repo: str) -> tuple[Any, Any]:
    """Load tokenizer + 4-bit nf4 base (fp16 compute) used for both measurement and training."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(hf_repo, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        hf_repo, quantization_config=bnb_cfg, device_map="auto", trust_remote_code=True,
    )
    return tokenizer, model


def _load_base_for_device(hf_repo: str, device: str) -> tuple[Any, Any]:
    """Load 4-bit nf4 on CUDA or float32 on CPU when GPU is contended."""
    if device != "cpu":
        return _load_4bit_base(hf_repo)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(hf_repo, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        hf_repo, torch_dtype=torch.float32, device_map={"": "cpu"}, trust_remote_code=True,
    )
    return tokenizer, model


def _make_optimizer(model: Any, lr: float, device: str) -> Any:
    if device == "cpu":
        import torch
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    from bitsandbytes.optim import PagedAdamW8bit
    return PagedAdamW8bit(model.parameters(), lr=lr)


def measure_dataset_bits(
    hf_repo: str,
    batch_jsonl: str | Path,
    *,
    max_length: int = 1024,
) -> tuple[float, int]:
    """Return (assistant-token surprise in bits under the 4-bit base, LoRA params per unit rank).

    Feeds estimate_min_lora_rank. params_per_rank = sum(in + out features) over every
    target Linear in the model, i.e. trainable LoRA parameters at r=1.
    """
    import gc
    import math

    import torch

    tokenizer, model = _load_4bit_base(hf_repo)
    model.eval()
    samples = [json.loads(line) for line in Path(batch_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    nats = 0.0
    with torch.no_grad():
        for item in samples:
            ids, mask, labels = _encode_example(tokenizer, item, max_length)
            out = model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device))
            logp = torch.log_softmax(out.logits[:, :-1, :].float(), dim=-1)
            tgt = labels[:, 1:].to(model.device)
            keep = tgt != -100
            nats += float(-logp.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)[keep].sum())
    params_per_rank = sum(
        m.in_features + m.out_features
        for name, m in model.named_modules()
        if name.rsplit(".", 1)[-1] in LORA_TARGET_MODULES and hasattr(m, "in_features")
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return nats / math.log(2.0), params_per_rank


def run_qlora_kl_training(
    *,
    hf_repo: str,
    batch_jsonl: str | Path,
    output_dir: str | Path,
    init_adapter: str | Path | None = None,
    kl_beta: float = 0.05,
    lora_r: int = 16,
    lr: float = 2e-4,
    epochs: int = 1,
    max_length: int = 4096,
    warmup_frac: float = 0.13,
    min_lr_ratio: float = 0.08,
) -> Path:
    """Run 4-bit QLoRA training on Turing (fp16 compute) with frozen-base KL anchor.

    Computes CE loss on assistant tokens (including <think>...</think> + tool_calls)
    and KL(P_theta || P_base) using model.disable_adapter() with zero extra VRAM.
    """
    import torch
    import torch.nn.functional as F
    from bitsandbytes.optim import PagedAdamW8bit
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tokenizer, base_model = _load_4bit_base(hf_repo)
    base_model = prepare_model_for_kbit_training(base_model)

    if init_adapter and Path(init_adapter).exists():
        model = PeftModel.from_pretrained(base_model, str(init_adapter), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGET_MODULES,
        )
        model = get_peft_model(base_model, lora_cfg)

    from rl_harness_proxy.phi_schedule import phi_lr_multiplier

    samples = [json.loads(line) for line in Path(batch_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    optimizer = PagedAdamW8bit(model.parameters(), lr=lr)
    total_steps = max(1, epochs * len(samples))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: phi_lr_multiplier(s, total_steps, warmup_frac=warmup_frac, min_ratio=min_lr_ratio),
    )
    model.train()

    for epoch in range(epochs):
        for step, item in enumerate(samples):
            input_ids, attention_mask, labels = _encode_example(tokenizer, item, max_length)
            input_ids = input_ids.to(model.device)
            attention_mask = attention_mask.to(model.device)
            labels = labels.to(model.device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            ce_loss = outputs.loss
            kl_loss = torch.zeros((), device=ce_loss.device)

            if kl_beta > 0.0:
                with torch.no_grad(), model.disable_adapter():
                    base_logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                shift_theta = outputs.logits[:, :-1, :].contiguous()
                shift_base = base_logits[:, :-1, :].contiguous()
                mask = (labels[:, 1:] != -100).unsqueeze(-1)
                log_p_theta = F.log_softmax(shift_theta.float(), dim=-1)
                p_theta = log_p_theta.exp()
                log_p_base = F.log_softmax(shift_base.float(), dim=-1)
                kl_per_tok = (p_theta * (log_p_theta - log_p_base)).sum(dim=-1, keepdim=True)
                kl_loss = (kl_per_tok * mask).sum() / mask.sum().clamp_min(1)
                loss = ce_loss + kl_beta * kl_loss
            else:
                loss = ce_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            print(f"[train] epoch={epoch} step={step} ce={float(ce_loss):.4f} kl={float(kl_loss):.4f}", flush=True)

    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))
    return out


def compute_group_advantages(
    rewards: list[float],
    *,
    pure_off_policy: bool = False,
    dr_grpo: bool = True,
) -> list[float]:
    """Compute Dr. GRPO centered advantages (r - mean) or legacy std-normalized GRPO."""
    if not rewards:
        return []
    if len(rewards) == 1 and pure_off_policy:
        return [1.0]
    mean_r = sum(rewards) / len(rewards)
    if dr_grpo:
        centered = [r - mean_r for r in rewards]
        return [0.0 for _ in rewards] if all(abs(c) < 1e-6 for c in centered) else centered
    var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std_r = var_r ** 0.5
    if std_r < 1e-6:
        return [0.0 for _ in rewards]
    return [(r - mean_r) / (std_r + 1e-6) for r in rewards]


def compute_grpo_loss_from_logprobs(
    logp_theta: Any,
    logp_ref: Any,
    logp_beh: Any,
    *,
    advantage: float,
    clip_eps: float = 0.2,
    kl_beta: float = 0.05,
    length_norm_const: float | None = None,
) -> tuple[Any, dict[str, float]]:
    """Clipped importance-sampled Dr. GRPO policy loss + Schulman k3 reverse-KL penalty.

    When `length_norm_const` is set (Dr. GRPO, REQ-24), normalizes token losses by
    a fixed constant instead of per-sequence `1/|o_i|` to remove length bias.
    """
    import torch

    log_ratio = torch.clamp(logp_theta - logp_beh.detach(), min=-10.0, max=10.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)

    adv_t = torch.tensor(advantage, dtype=logp_theta.dtype, device=logp_theta.device)
    token_pg = -torch.min(ratio * adv_t, clipped_ratio * adv_t)

    log_ref_diff = torch.clamp(logp_ref.detach() - logp_theta, min=-10.0, max=10.0)
    token_kl = torch.exp(log_ref_diff) - log_ref_diff - 1.0

    if length_norm_const is not None and length_norm_const > 0:
        pg_loss = token_pg.sum() / float(length_norm_const)
        approx_kl = token_kl.sum() / float(length_norm_const)
    else:
        pg_loss = token_pg.mean()
        approx_kl = token_kl.mean()

    total_loss = pg_loss + kl_beta * approx_kl
    metrics = {
        "pg_loss": float(pg_loss.detach().item()),
        "kl": float(approx_kl.detach().item()),
        "mean_ratio": float(ratio.detach().mean().item()),
    }
    return total_loss, metrics


def run_hybrid_grpo_training(
    *,
    hf_repo: str,
    groups: list[list[dict[str, Any]]],
    output_dir: str | Path,
    init_adapter: str | Path | None = None,
    kl_beta: float = 0.05,
    clip_eps: float = 0.2,
    lora_r: int = 0,
    lr: float = 1e-4,
    epochs: int = 2,
    max_length: int = 1024,
    vram_target_gb: float = 6.0,
    vram_ceiling_gb: float = 14.0,
    allow_cpu_fallback: bool = True,
    warmup_frac: float = 0.13,
    min_lr_ratio: float = 0.08,
) -> Path:
    """Run 4-bit QLoRA (or CPU fallback) hybrid off-policy/on-policy GRPO with Schulman k3 KL anchor."""
    import gc
    import math
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    device = select_training_device(
        target_gb=vram_target_gb, hard_ceiling_gb=vram_ceiling_gb, allow_cpu_fallback=allow_cpu_fallback
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tokenizer, base_model = _load_base_for_device(hf_repo, device)
    base_model.config.use_cache = False

    if lora_r <= 0 and not (init_adapter and Path(init_adapter).exists()):
        # Information-theoretic rank selection (per ..\rl_v2\docs\references\rank.md)
        base_model.eval()
        nats = 0.0
        with torch.no_grad():
            for group in groups:
                for rollout in group:
                    if float(rollout.get("reward", 0.0)) <= 0.0:
                        continue
                    ids, mask, lbls = _encode_example(tokenizer, rollout, max_length)
                    out_b = base_model(input_ids=ids.to(base_model.device), attention_mask=mask.to(base_model.device))
                    logp = torch.log_softmax(out_b.logits[:, :-1, :].float(), dim=-1)
                    tgt = lbls[:, 1:].to(base_model.device)
                    keep = tgt != -100
                    nats += float(-logp.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)[keep].sum())
        params_per_rank = sum(
            m.in_features + m.out_features
            for name, m in base_model.named_modules()
            if name.rsplit(".", 1)[-1] in LORA_TARGET_MODULES and hasattr(m, "in_features")
        )
        lora_r = estimate_min_lora_rank(nats / math.log(2.0), params_per_rank)
        print(f"[rank.md] dataset_bits={nats / math.log(2.0):.0f} params_per_rank={params_per_rank} -> lora_r={lora_r}", flush=True)

    if device != "cpu":
        base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)

    if init_adapter and Path(init_adapter).exists():
        model = PeftModel.from_pretrained(base_model, str(init_adapter), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGET_MODULES,
        )
        model = get_peft_model(base_model, lora_cfg)

    from rl_harness_proxy.phi_schedule import phi_lr_multiplier

    optimizer = _make_optimizer(model, lr, device)
    total_steps = max(1, epochs * len(groups))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: phi_lr_multiplier(s, total_steps, warmup_frac=warmup_frac, min_ratio=min_lr_ratio),
    )
    model.train()

    for epoch in range(epochs):
        for g_idx, group in enumerate(groups):
            rewards = [float(r["reward"]) for r in group]
            pure_off = len(group) == 1 and group[0].get("policy_source") == "off_policy"
            advantages = compute_group_advantages(rewards, pure_off_policy=pure_off)

            optimizer.zero_grad()
            active = 0
            for rollout, adv in zip(group, advantages):
                if abs(adv) < 1e-6:
                    continue
                input_ids, attention_mask, labels = _encode_example(tokenizer, rollout, max_length)
                input_ids = input_ids.to(model.device)
                attention_mask = attention_mask.to(model.device)
                labels = labels.to(model.device)

                keep = labels[:, 1:] != -100
                nz = keep[0].nonzero(as_tuple=False).squeeze(-1)
                if nz.numel() == 0:
                    continue
                c_start, c_end = int(nz[0]), int(nz[-1]) + 1
                comp_tgt = labels[:, 1 + c_start : 1 + c_end].clamp_min(0)
                comp_keep = keep[:, c_start:c_end]

                # Slice to completion tokens BEFORE fp32 cast to keep peak VRAM <= 6 GB.
                logits_theta = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, c_start:c_end, :].float()
                logp_theta = torch.log_softmax(logits_theta, dim=-1).gather(-1, comp_tgt.unsqueeze(-1)).squeeze(-1)[comp_keep]
                del logits_theta

                with torch.no_grad(), model.disable_adapter():
                    logits_ref = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, c_start:c_end, :].float()
                    logp_ref = torch.log_softmax(logits_ref, dim=-1).gather(-1, comp_tgt.unsqueeze(-1)).squeeze(-1)[comp_keep]
                    del logits_ref

                loss, m = compute_grpo_loss_from_logprobs(
                    logp_theta,
                    logp_ref,
                    logp_ref,
                    advantage=adv,
                    clip_eps=clip_eps,
                    kl_beta=kl_beta,
                    length_norm_const=float(max_length),
                )
                (loss / max(1, len(group))).backward()
                del loss, logp_theta, logp_ref
                active += 1
                print(
                    f"[grpo] epoch={epoch} group={g_idx} src={rollout.get('policy_source')} "
                    f"adv={adv:+.2f} pg={m['pg_loss']:.4f} kl={m['kl']:.4f}",
                    flush=True,
                )

            if active > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            torch.cuda.empty_cache()

    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))
    peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3) if torch.cuda.is_available() else 0.0
    print(f"[grpo] peak_torch_vram={peak_gb:.2f}GB", flush=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def compute_dpo_loss_from_logprobs(
    logp_w_theta: Any,
    logp_w_ref: Any,
    logp_l_theta: Any,
    logp_l_ref: Any,
    *,
    beta: float = 0.1,
) -> tuple[Any, dict[str, float]]:
    """Offline DPO loss pushing winner (y_off / y_w) up and loser (y_4B / y_l) down."""
    import torch.nn.functional as F

    dw = (logp_w_theta - logp_w_ref.detach()).sum()
    dl = (logp_l_theta - logp_l_ref.detach()).sum()
    margin = beta * (dw - dl)
    loss = -F.logsigmoid(margin)
    return loss, {
        "margin": float(margin.detach().item()),
        "reward_w": float((beta * dw).detach().item()),
        "reward_l": float((beta * dl).detach().item()),
    }


def compute_kto_loss_from_logprobs(
    logp_theta: Any,
    logp_ref: Any,
    *,
    is_desirable: bool,
    kl_baseline: float = 0.0,
    beta: float = 0.1,
    lambda_desirable: float = 1.0,
    lambda_undesirable: float = 1.0,
) -> tuple[Any, dict[str, float]]:
    """Zero-rollout KTO loss for unpaired positive (verified_win=1) or negative (0) turns."""
    import torch

    delta = (logp_theta - logp_ref.detach()).sum()
    z0 = torch.tensor(kl_baseline, dtype=logp_theta.dtype, device=logp_theta.device)
    if is_desirable:
        loss = lambda_desirable * (1.0 - torch.sigmoid(beta * (delta - z0)))
    else:
        loss = lambda_undesirable * (1.0 - torch.sigmoid(beta * (z0 - delta)))
    return loss, {"delta": float(delta.detach().item()), "z0": kl_baseline}


def extract_organic_dpo_pairs(store: Any, bucket_id: str) -> list[dict[str, Any]]:
    """Build organic (y_w, y_l) DPO pairs from logged failed turns followed by wins in the same session."""
    with store.connect() as con:
        rows = [
            dict(r)
            for r in con.execute(
                """SELECT id, session_id, messages_json, response_json, verified_win, tool_valid
                   FROM trajectories
                   WHERE bucket_id = ? AND is_held_out = 0 AND terms_eligible = 1
                     AND verified_win IN (0, 1)
                   ORDER BY session_id, id ASC""",
                (bucket_id,),
            ).fetchall()
        ]
    by_session: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_session.setdefault(r["session_id"], []).append(r)

    pairs: list[dict[str, Any]] = []
    for sess_rows in by_session.values():
        last_loser: dict[str, Any] | None = None
        for r in sess_rows:
            if r["verified_win"] == 0:
                last_loser = r
            elif (
                r["verified_win"] == 1
                and r["tool_valid"] == 1
                and last_loser is not None
                and r["messages_json"] == last_loser["messages_json"]
            ):
                w_msgs = format_training_messages(r["messages_json"], r["response_json"])
                l_msgs = format_training_messages(last_loser["messages_json"], last_loser["response_json"])
                if w_msgs is not None and l_msgs is not None:
                    pairs.append({"winner": {"messages": w_msgs}, "loser": {"messages": l_msgs}})
                last_loser = None
    return pairs


def run_contrastive_training(
    *,
    hf_repo: str,
    samples: list[dict[str, Any]],
    output_dir: str | Path,
    mode: str = "dpo",
    init_adapter: str | Path | None = None,
    beta: float = 0.1,
    lora_r: int = 8,
    lr: float = 1e-4,
    epochs: int = 1,
    max_length: int = 1024,
    vram_target_gb: float = 6.0,
    vram_ceiling_gb: float = 14.0,
    allow_cpu_fallback: bool = True,
) -> Path:
    """Run <=6GB VRAM-guarded (or CPU fallback) Offline DPO or KTO training."""
    import gc
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    if mode not in ("dpo", "kto"):
        raise ValueError(f"Unsupported contrastive mode: {mode}")

    device = select_training_device(
        target_gb=vram_target_gb, hard_ceiling_gb=vram_ceiling_gb, allow_cpu_fallback=allow_cpu_fallback
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tokenizer, base_model = _load_base_for_device(hf_repo, device)
    base_model.config.use_cache = False
    if device != "cpu":
        base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)

    if init_adapter and Path(init_adapter).exists():
        model = PeftModel.from_pretrained(base_model, str(init_adapter), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGET_MODULES,
        )
        model = get_peft_model(base_model, lora_cfg)

    from rl_harness_proxy.phi_schedule import phi_lr_multiplier

    optimizer = _make_optimizer(model, lr, device)
    total_steps = max(1, epochs * len(groups))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: phi_lr_multiplier(s, total_steps, warmup_frac=warmup_frac, min_ratio=min_lr_ratio),
    )
    model.train()

    def _completion_logps(item: dict[str, Any]) -> tuple[Any, Any] | None:
        input_ids, attention_mask, labels = _encode_example(tokenizer, item, max_length)
        input_ids = input_ids.to(model.device)
        attention_mask = attention_mask.to(model.device)
        labels = labels.to(model.device)
        keep = labels[:, 1:] != -100
        nz = keep[0].nonzero(as_tuple=False).squeeze(-1)
        if nz.numel() == 0:
            return None
        c_start, c_end = int(nz[0]), int(nz[-1]) + 1
        comp_tgt = labels[:, 1 + c_start : 1 + c_end].clamp_min(0)
        comp_keep = keep[:, c_start:c_end]
        logits_theta = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, c_start:c_end, :].float()
        lp_theta = torch.log_softmax(logits_theta, dim=-1).gather(-1, comp_tgt.unsqueeze(-1)).squeeze(-1)[comp_keep]
        del logits_theta
        with torch.no_grad(), model.disable_adapter():
            logits_ref = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, c_start:c_end, :].float()
            lp_ref = torch.log_softmax(logits_ref, dim=-1).gather(-1, comp_tgt.unsqueeze(-1)).squeeze(-1)[comp_keep]
            del logits_ref
        return lp_theta, lp_ref

    running_kl = 0.0
    for epoch in range(epochs):
        for step, item in enumerate(samples):
            optimizer.zero_grad()
            if mode == "dpo":
                w_pair = _completion_logps(item["winner"])
                l_pair = _completion_logps(item["loser"])
                if w_pair is None or l_pair is None:
                    continue
                loss, m = compute_dpo_loss_from_logprobs(w_pair[0], w_pair[1], l_pair[0], l_pair[1], beta=beta)
                print(f"[dpo] epoch={epoch} step={step} margin={m['margin']:.4f}", flush=True)
            else:
                pair = _completion_logps(item)
                if pair is None:
                    continue
                is_pos = bool(item.get("is_desirable", True))
                loss, m = compute_kto_loss_from_logprobs(pair[0], pair[1], is_desirable=is_pos, kl_baseline=running_kl, beta=beta)
                running_kl = 0.9 * running_kl + 0.1 * max(0.0, float((pair[0].detach() - pair[1].detach()).sum().item()))
                print(f"[kto] epoch={epoch} step={step} pos={is_pos} delta={m['delta']:.4f}", flush=True)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            del loss
            torch.cuda.empty_cache()

    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def find_unsloth_python(repo_root: str | Path | None = None) -> Path | None:
    """Locate the Python 3.12 `.venv_unsloth` interpreter (or `RL_UNSLOTH_PYTHON`)."""
    import os

    env_py = os.environ.get("RL_UNSLOTH_PYTHON")
    if env_py and Path(env_py).is_file():
        return Path(env_py)
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parent.parent
    for rel in (".venv_unsloth/Scripts/python.exe", ".venv_unsloth/bin/python"):
        cand = root / rel
        if cand.is_file():
            return cand
    return None


def run_unsloth_gguf_training(
    *,
    model_name: str,
    samples: list[dict[str, Any]],
    output_dir: str | Path,
    lora_r: int = 8,
    max_seq_length: int = 1024,
    max_steps: int = 20,
    lr: float = 1e-4,
    offload_layers: str = "auto",
    save_gguf_lora: str | Path | None = None,
    vram_target_gb: float = 6.0,
    vram_ceiling_gb: float = 14.0,
    allow_cpu_fallback: bool = True,
    dry_run: bool = False,
    unsloth_python: str | Path | None = None,
) -> Path:
    """Run Unsloth GGUF-native LoRA training in the isolated `.venv_unsloth` subprocess."""
    import os
    import subprocess
    from rl_harness_proxy.vram_guard import select_training_device

    py_exe = Path(unsloth_python) if unsloth_python else find_unsloth_python()
    if py_exe is None or not py_exe.is_file():
        raise FileNotFoundError("Unsloth Python 3.12 venv not found (.venv_unsloth)")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_jsonl = out / "unsloth_train.jsonl"
    train_jsonl.write_text(
        "\n".join(json.dumps({"messages": s["messages"]}) for s in samples) + "\n",
        encoding="utf-8",
    )

    device = select_training_device(
        target_gb=vram_target_gb,
        hard_ceiling_gb=vram_ceiling_gb,
        allow_cpu_fallback=allow_cpu_fallback,
    )
    env = os.environ.copy()
    if device == "cpu" or dry_run:
        env["UNSLOTH_FORCE_CPU"] = "1"

    worker = Path(__file__).resolve().with_name("unsloth_worker.py")
    cmd = [
        str(py_exe),
        str(worker),
        "--model-name",
        model_name,
        "--train-jsonl",
        str(train_jsonl),
        "--output-dir",
        str(out),
        "--lora-r",
        str(lora_r),
        "--max-seq-length",
        str(max_seq_length),
        "--max-steps",
        str(max_steps),
        "--lr",
        str(lr),
        "--offload-layers",
        offload_layers,
    ]
    if save_gguf_lora is not None:
        cmd.extend(["--save-gguf-lora", str(save_gguf_lora)])
    if dry_run:
        cmd.append("--dry-run")

    subprocess.run(cmd, env=env, check=True)
    return out


