"""Google Model Specializer harness for rl_harness_proxy.

Implements the state-gated domain-adaptation pipeline:
1. EDA & leakage audit (`audit_dataset_eda`)
2. Group-disjoint train/eval split (`split_by_group`)
3. Untuned baseline evaluation (`evaluate_baseline`)
4. APO vs SFT/QLoRA strategy selection (`select_strategy`)
5. Log-grounded Auditor verification (`audit_claims`)
6. Strict Baseline-Retention Gate (`apply_baseline_retention_gate`)
7. ProxyStore / manifest pointer persistence (`apply_specializer_decision_to_store`)
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from rl_harness_proxy.consolidator import atomic_write_manifest_pointer
from rl_harness_proxy.store import ProxyStore


@dataclass(frozen=True)
class EDAReport:
    total_rows: int
    unique_groups: int
    duplicate_prompts: int
    missing_group_rows: int
    label_counts: dict[str, int]
    passed: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GroupSplit:
    train_rows: tuple[dict[str, Any], ...]
    eval_rows: tuple[dict[str, Any], ...]
    train_groups: frozenset[str]
    eval_groups: frozenset[str]


@dataclass(frozen=True)
class EvalReceipt:
    stage: str  # "baseline" | "tuned"
    strategy: str  # "baseline" | "apo" | "sft_qlora"
    score: float
    sample_count: int
    artifact_path: str = ""
    details: dict[str, Any] | None = None


@dataclass(frozen=True)
class StrategyDecision:
    strategy: str  # "apo" | "sft_qlora"
    reason: str
    train_rows: int
    unique_groups: int


@dataclass(frozen=True)
class AuditVerdict:
    approved: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class RetentionVerdict:
    promoted: bool
    selected_strategy: str
    selected_artifact_path: str
    baseline_score: float
    tuned_score: float
    reason: str


def audit_dataset_eda(rows: Sequence[dict[str, Any]], *, min_rows: int = 4, min_groups: int = 2) -> EDAReport:
    """Audit dataset integrity: row count, group coverage, duplicate prompts, and label balance."""
    if not rows:
        return EDAReport(0, 0, 0, 0, {}, False, ("empty_dataset",))
    seen_prompts: set[str] = set()
    dups = 0
    missing_grp = 0
    groups: set[str] = set()
    labels: Counter[str] = Counter()
    for r in rows:
        gid = str(r.get("group_id") or "").strip()
        if not gid:
            missing_grp += 1
        else:
            groups.add(gid)
        prompt = str(r.get("prompt") or r.get("question") or "").strip()
        if prompt in seen_prompts:
            dups += 1
        elif prompt:
            seen_prompts.add(prompt)
        lbl = str(r.get("label") if r.get("label") is not None else r.get("gold", "")).strip()
        if lbl:
            labels[lbl] += 1

    reasons: list[str] = []
    if len(rows) < min_rows:
        reasons.append(f"insufficient_rows:{len(rows)}<{min_rows}")
    if len(groups) < min_groups:
        reasons.append(f"insufficient_groups:{len(groups)}<{min_groups}")
    if missing_grp > 0:
        reasons.append(f"missing_group_id:{missing_grp}")
    return EDAReport(
        total_rows=len(rows),
        unique_groups=len(groups),
        duplicate_prompts=dups,
        missing_group_rows=missing_grp,
        label_counts=dict(labels),
        passed=len(reasons) == 0,
        reasons=tuple(reasons),
    )


def split_by_group(
    rows: Sequence[dict[str, Any]],
    *,
    eval_fraction: float = 0.25,
    seed: int = 42,
) -> GroupSplit:
    """Deterministically partition rows by `group_id` with zero group overlap."""
    if not 0.0 < eval_fraction < 1.0:
        raise ValueError(f"eval_fraction must be in (0, 1), got {eval_fraction}")
    by_group: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        gid = str(r.get("group_id") or "").strip()
        if not gid:
            raise ValueError("Every row requires a non-empty 'group_id' for group-disjoint splitting")
        by_group.setdefault(gid, []).append(dict(r))
    if len(by_group) < 2:
        raise ValueError("Need at least 2 distinct groups to form a group-disjoint split")

    groups = sorted(by_group)
    random.Random(seed).shuffle(groups)
    n_eval = max(1, min(len(groups) - 1, int(round(len(groups) * eval_fraction))))
    eval_g = frozenset(groups[:n_eval])
    train_g = frozenset(groups[n_eval:])
    assert not (eval_g & train_g)

    train_rows = tuple(item for g in groups[n_eval:] for item in by_group[g])
    eval_rows = tuple(item for g in groups[:n_eval] for item in by_group[g])
    return GroupSplit(train_rows=train_rows, eval_rows=eval_rows, train_groups=train_g, eval_groups=eval_g)


def evaluate_baseline(
    eval_rows: Sequence[dict[str, Any]],
    score_fn: Callable[[Sequence[dict[str, Any]]], float],
) -> EvalReceipt:
    """Measure untuned baseline score on the held-out group-disjoint eval slice."""
    if not eval_rows:
        raise ValueError("eval_rows cannot be empty")
    sc = float(score_fn(eval_rows))
    return EvalReceipt(stage="baseline", strategy="baseline", score=sc, sample_count=len(eval_rows))


def select_strategy(
    eda: EDAReport,
    *,
    train_rows: int,
    has_gpu_budget: bool = True,
    apo_row_threshold: int = 200,
    prefer_prompt_only: bool = False,
) -> StrategyDecision:
    """Choose APO (prompt optimization) vs SFT/QLoRA adapter tuning from EDA and budget."""
    if not eda.passed:
        raise ValueError(f"Cannot select strategy when EDA failed: {eda.reasons}")
    if prefer_prompt_only or not has_gpu_budget or train_rows < apo_row_threshold:
        why = (
            "prefer_prompt_only" if prefer_prompt_only
            else ("no_gpu_budget" if not has_gpu_budget else f"small_dataset:{train_rows}<{apo_row_threshold}")
        )
        return StrategyDecision(strategy="apo", reason=why, train_rows=train_rows, unique_groups=eda.unique_groups)
    return StrategyDecision(
        strategy="sft_qlora",
        reason=f"sufficient_rows:{train_rows}>={apo_row_threshold}_with_gpu",
        train_rows=train_rows,
        unique_groups=eda.unique_groups,
    )


def audit_claims(
    claimed: dict[str, Any],
    *,
    baseline: EvalReceipt,
    tuned: EvalReceipt,
    raw_log_records: Iterable[dict[str, Any]] | None = None,
    tol: float = 1e-6,
) -> AuditVerdict:
    """Log-grounded Auditor: verify claimed scores, counts, and strategy match raw receipts."""
    reasons: list[str] = []
    if claimed.get("strategy") != tuned.strategy:
        reasons.append(f"strategy_mismatch:{claimed.get('strategy')}!={tuned.strategy}")
    if claimed.get("sample_count") != tuned.sample_count or baseline.sample_count != tuned.sample_count:
        reasons.append(f"sample_count_mismatch:{claimed.get('sample_count')} vs {baseline.sample_count}/{tuned.sample_count}")
    if abs(float(claimed.get("baseline_score", float("nan"))) - baseline.score) > tol:
        reasons.append("baseline_score_mismatch")
    if abs(float(claimed.get("tuned_score", float("nan"))) - tuned.score) > tol:
        reasons.append("tuned_score_mismatch")
    if raw_log_records is not None:
        log_list = list(raw_log_records)
        if len(log_list) != tuned.sample_count:
            reasons.append(f"log_count_mismatch:{len(log_list)}!={tuned.sample_count}")
        elif log_list:
            logged_acc = sum(1 for r in log_list if r.get("correct")) / len(log_list)
            if abs(logged_acc - tuned.score) > 1e-4:
                reasons.append(f"log_score_mismatch:{logged_acc:.4f}!={tuned.score:.4f}")
    return AuditVerdict(approved=len(reasons) == 0, reasons=tuple(reasons))


def apply_baseline_retention_gate(
    baseline: EvalReceipt,
    tuned: EvalReceipt,
    auditor: AuditVerdict,
) -> RetentionVerdict:
    """Strict Baseline-Retention Gate: revert to baseline if Auditor vetoes or tuned <= baseline."""
    if not auditor.approved:
        return RetentionVerdict(
            promoted=False,
            selected_strategy="baseline",
            selected_artifact_path="",
            baseline_score=baseline.score,
            tuned_score=tuned.score,
            reason=f"auditor_veto:{','.join(auditor.reasons)}",
        )
    if tuned.score <= baseline.score:
        return RetentionVerdict(
            promoted=False,
            selected_strategy="baseline",
            selected_artifact_path="",
            baseline_score=baseline.score,
            tuned_score=tuned.score,
            reason=f"no_gain_over_baseline:{tuned.score:.4f}<={baseline.score:.4f}",
        )
    return RetentionVerdict(
        promoted=True,
        selected_strategy=tuned.strategy,
        selected_artifact_path=tuned.artifact_path,
        baseline_score=baseline.score,
        tuned_score=tuned.score,
        reason=f"promoted:{tuned.strategy}:{tuned.score:.4f}>{baseline.score:.4f}",
    )


def apply_specializer_decision_to_store(
    store: ProxyStore,
    bucket_id: str,
    verdict: RetentionVerdict,
    *,
    bucket_dir: Path | None = None,
) -> None:
    """Persist specializer promotion/reversion into ProxyStore and manifest pointer."""
    route = store.get_bucket_route(bucket_id)
    if route is None:
        raise ValueError(f"Unknown bucket_id: {bucket_id}")
    if verdict.promoted:
        store.set_bucket_status(bucket_id, "active")
        with store.connect() as con:
            con.execute(
                "UPDATE adapter_buckets SET parity_score = ? WHERE bucket_id = ?",
                (float(verdict.tuned_score), bucket_id),
            )
        if bucket_dir is not None and verdict.selected_artifact_path:
            atomic_write_manifest_pointer(bucket_dir, Path(verdict.selected_artifact_path))
    else:
        store.set_bucket_status(bucket_id, "shadow")
        with store.connect() as con:
            con.execute(
                "UPDATE adapter_buckets SET parity_score = ? WHERE bucket_id = ?",
                (float(verdict.baseline_score), bucket_id),
            )


def load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
