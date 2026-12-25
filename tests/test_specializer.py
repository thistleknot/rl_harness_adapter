"""CPU-only unit tests for rl_harness_proxy.specializer (Google Model Specializer)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl_harness_proxy.specializer import (
    EvalReceipt,
    apply_baseline_retention_gate,
    apply_specializer_decision_to_store,
    audit_claims,
    audit_dataset_eda,
    evaluate_baseline,
    select_strategy,
    split_by_group,
)
from rl_harness_proxy.store import ProxyStore


def _make_rows(n_groups: int = 8, per_group: int = 3) -> list[dict]:
    rows = []
    for g in range(n_groups):
        for j in range(per_group):
            rows.append({
                "group_id": f"story-{g}",
                "prompt": f"Question {g}-{j}?",
                "label": "yes" if (g + j) % 2 == 0 else "no",
            })
    return rows


def test_eda_and_group_disjoint_split() -> None:
    rows = _make_rows(8, 3)
    eda = audit_dataset_eda(rows)
    assert eda.passed is True
    assert eda.unique_groups == 8

    split = split_by_group(rows, eval_fraction=0.25, seed=42)
    assert not (split.train_groups & split.eval_groups)
    assert len(split.train_rows) + len(split.eval_rows) == len(rows)

    bad_rows = [{"prompt": "no group", "label": "yes"}] * 5
    bad_eda = audit_dataset_eda(bad_rows)
    assert bad_eda.passed is False
    assert any("missing_group_id" in r for r in bad_eda.reasons)


def test_apo_vs_sft_strategy_routing() -> None:
    small_eda = audit_dataset_eda(_make_rows(10, 4))
    assert select_strategy(small_eda, train_rows=30, has_gpu_budget=True).strategy == "apo"
    assert select_strategy(small_eda, train_rows=500, has_gpu_budget=False).strategy == "apo"
    assert select_strategy(small_eda, train_rows=500, has_gpu_budget=True).strategy == "sft_qlora"


def test_auditor_and_baseline_retention_gate_with_store(tmp_path: Path) -> None:
    db_path = tmp_path / "router.db"
    store = ProxyStore(db_path)
    bucket_id = "opencode:qwen4_research"

    rows = _make_rows(6, 2)
    split = split_by_group(rows, eval_fraction=0.33, seed=7)
    base = evaluate_baseline(split.eval_rows, lambda rs: 0.50)

    # 1. Equal score -> reverts to baseline (not promoted)
    tied = EvalReceipt("tuned", "apo", score=0.50, sample_count=len(split.eval_rows))
    ok_audit = audit_claims(
        {"strategy": "apo", "sample_count": len(split.eval_rows), "baseline_score": 0.50, "tuned_score": 0.50},
        baseline=base,
        tuned=tied,
    )
    assert ok_audit.approved is True
    v_tie = apply_baseline_retention_gate(base, tied, ok_audit)
    assert v_tie.promoted is False and v_tie.selected_strategy == "baseline"
    apply_specializer_decision_to_store(store, bucket_id, v_tie)
    assert store.get_bucket_route(bucket_id).status == "shadow"

    # 2. Auditor veto on mismatched raw log -> reverts even if claimed score is higher
    win = EvalReceipt("tuned", "sft_qlora", score=0.75, sample_count=len(split.eval_rows), artifact_path=str(tmp_path / "cand"))
    bad_logs = [{"correct": False} for _ in split.eval_rows]
    vetoed = audit_claims(
        {"strategy": "sft_qlora", "sample_count": len(split.eval_rows), "baseline_score": 0.50, "tuned_score": 0.75},
        baseline=base,
        tuned=win,
        raw_log_records=bad_logs,
    )
    assert vetoed.approved is False
    v_veto = apply_baseline_retention_gate(base, win, vetoed)
    assert v_veto.promoted is False and "auditor_veto" in v_veto.reason

    # 3. Verified improvement -> promotes bucket to active and writes atomic manifest pointer
    bucket_dir = tmp_path / "bucket"
    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    good_logs = [{"correct": i < int(0.75 * len(split.eval_rows))} for i in range(len(split.eval_rows))]
    exact_win = EvalReceipt("tuned", "sft_qlora", score=sum(1 for r in good_logs if r["correct"]) / len(good_logs), sample_count=len(split.eval_rows), artifact_path=str(cand_dir))
    pass_audit = audit_claims(
        {"strategy": "sft_qlora", "sample_count": len(split.eval_rows), "baseline_score": 0.50, "tuned_score": exact_win.score},
        baseline=base,
        tuned=exact_win,
        raw_log_records=good_logs,
    )
    assert pass_audit.approved is True
    v_win = apply_baseline_retention_gate(base, exact_win, pass_audit)
    assert v_win.promoted is True and v_win.selected_strategy == "sft_qlora"
    apply_specializer_decision_to_store(store, bucket_id, v_win, bucket_dir=bucket_dir)
    assert store.get_bucket_route(bucket_id).status == "active"
    assert json.loads((bucket_dir / "current.json").read_text(encoding="utf-8"))["active_dir"] == str(cand_dir.resolve())
