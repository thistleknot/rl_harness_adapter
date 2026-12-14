"""Idle-triggered QLoRA consolidation, atomic pointer swap, and rollback (REQ-8..14)."""
from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from rl_harness_proxy.store import ProxyStore
from rl_harness_proxy.trainer import export_batch_jsonl


@dataclass
class ConsolidationConfig:
    """Parameters governing idle consolidation (kept configurable per interpretations.md)."""
    adapter_root: Path = Path("adapters")
    idle_minutes: float = 20.0
    min_new_rows: int = 32
    replay_ratio: float = 1.0
    kl_beta: float = 0.05
    require_reasoning: bool = False


def system_is_idle(store: ProxyStore, idle_minutes: float) -> bool:
    """Return True if no trajectory was logged within idle_minutes."""
    with store.connect() as con:
        row = con.execute(
            "SELECT (julianday('now') - julianday(MAX(created_at))) * 1440.0 AS mins FROM trajectories"
        ).fetchone()
    if row is None or row["mins"] is None:
        return True
    return float(row["mins"]) >= idle_minutes


def sample_training_batch(
    store: ProxyStore,
    bucket_id: str,
    *,
    min_new_rows: int,
    replay_ratio: float = 1.0,
    limit: int = 64,
) -> tuple[list[dict], list[dict]]:
    """Sample new verified, schema-valid, terms-eligible, reasoning-valid non-held-out rows + replay."""
    with store.connect() as con:
        new_rows = [
            dict(r)
            for r in con.execute(
                """SELECT * FROM trajectories
                   WHERE bucket_id = ?
                     AND verified_win = 1
                     AND tool_valid = 1
                     AND terms_eligible = 1
                     AND has_valid_reasoning = 1
                     AND is_held_out = 0
                     AND trained_on = 0
                   ORDER BY id DESC LIMIT ?""",
                (bucket_id, limit),
            ).fetchall()
        ]
        if len(new_rows) < min_new_rows:
            return [], []

        replay_limit = max(0, int(len(new_rows) * replay_ratio))
        replay_rows = [
            dict(r)
            for r in con.execute(
                """SELECT * FROM trajectories
                   WHERE bucket_id = ?
                     AND verified_win = 1
                     AND tool_valid = 1
                     AND terms_eligible = 1
                     AND has_valid_reasoning = 1
                     AND is_held_out = 0
                     AND trained_on = 1
                   ORDER BY RANDOM() LIMIT ?""",
                (bucket_id, replay_limit),
            ).fetchall()
        ]
    return new_rows, replay_rows


def sample_contrastive_batch(
    store: ProxyStore,
    bucket_id: str,
    *,
    min_new_rows: int = 1,
    limit: int = 64,
) -> tuple[list[dict], list[dict]]:
    """Sample verified_win=1 positives and verified_win=0 negatives for KTO/DPO."""
    with store.connect() as con:
        pos_rows = [
            dict(r)
            for r in con.execute(
                """SELECT * FROM trajectories
                   WHERE bucket_id = ?
                     AND verified_win = 1
                     AND tool_valid = 1
                     AND terms_eligible = 1
                     AND has_valid_reasoning = 1
                     AND is_held_out = 0
                     AND trained_on = 0
                   ORDER BY id DESC LIMIT ?""",
                (bucket_id, limit),
            ).fetchall()
        ]
        neg_rows = [
            dict(r)
            for r in con.execute(
                """SELECT * FROM trajectories
                   WHERE bucket_id = ?
                     AND verified_win = 0
                     AND terms_eligible = 1
                     AND has_valid_reasoning = 1
                     AND is_held_out = 0
                     AND trained_on = 0
                   ORDER BY id ASC LIMIT ?""",
                (bucket_id, limit),
            ).fetchall()
        ]
    if len(pos_rows) < min_new_rows and not neg_rows:
        return [], []
    return pos_rows, neg_rows


def build_kto_samples(
    positives: list[dict],
    negatives: list[dict],
    *,
    tools: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build KTO records from positives and first-failure-sliced negatives."""
    from rl_harness_proxy.trace_filter import slice_rollout_at_first_failure
    from rl_harness_proxy.trainer import build_training_records

    samples: list[dict[str, Any]] = [
        {**r, "is_desirable": True} for r in build_training_records(positives, tools=tools)
    ]
    by_session: dict[str, list[dict]] = {}
    for row in negatives:
        by_session.setdefault(str(row.get("session_id") or "default"), []).append(row)

    for sess_rows in by_session.values():
        sess_rows.sort(key=lambda r: int(r.get("id") or 0))
        sliced = slice_rollout_at_first_failure(sess_rows, 0)
        for item in sliced:
            if float(item.get("loss_weight", 0.0)) <= 0.0:
                continue
            for rec in build_training_records([item], tools=tools):
                samples.append({**rec, "is_desirable": False})
    return samples


def atomic_write_manifest_pointer(bucket_dir: Path, candidate_dir: Path) -> Path:
    """Windows-safe atomic pointer update via temp file + Path.replace()."""
    bucket_dir.mkdir(parents=True, exist_ok=True)
    pointer_file = bucket_dir / "current.json"
    tmp_file = bucket_dir / "current.json.tmp"
    tmp_file.write_text(json.dumps({"active_dir": str(candidate_dir.resolve())}), encoding="utf-8")
    tmp_file.replace(pointer_file)
    return pointer_file


def consolidate_once(
    store: ProxyStore,
    cfg: ConsolidationConfig,
    *,
    stop_inference_fn: Callable[[], None],
    start_inference_fn: Callable[[], None],
    train_fn: Callable[[str, Path, Path, str | None, float], Path],
    convert_gguf_fn: Callable[[Path, str, Path], Path],
    eval_parity_fn: Callable[[str, Path], float],
) -> dict[str, str]:
    """Run one idle consolidation pass across eligible buckets."""
    if not system_is_idle(store, cfg.idle_minutes):
        return {}

    with store.connect() as con:
        buckets = [
            dict(r)
            for r in con.execute(
                """SELECT b.*, m.hf_repo
                   FROM adapter_buckets b
                   JOIN base_model_profiles m ON b.base_model_id = m.model_id
                   WHERE b.status != 'oracle_only'"""
            ).fetchall()
        ]

    work: list[tuple[dict, list[dict], list[dict]]] = []
    for b in buckets:
        new_rows, replay_rows = sample_training_batch(
            store,
            b["bucket_id"],
            min_new_rows=cfg.min_new_rows,
            replay_ratio=cfg.replay_ratio,
        )
        if new_rows:
            work.append((b, new_rows, replay_rows))

    if not work:
        return {}

    results: dict[str, str] = {}
    stop_inference_fn()
    try:
        for b, new_rows, replay_rows in work:
            bucket_id = b["bucket_id"]
            safe_name = bucket_id.replace(":", "_")
            bucket_dir = cfg.adapter_root / safe_name
            cand_dir = bucket_dir / f"cand_{int(time.time())}"
            batch_file = bucket_dir / f"batch_{int(time.time())}.jsonl"
            cand_dir.mkdir(parents=True, exist_ok=True)

            with store.connect() as con:
                run_id = int(
                    con.execute(
                        """INSERT INTO consolidation_runs
                           (bucket_id, status, new_rows_count, replay_rows_count, kl_beta, candidate_peft_path)
                           VALUES (?, 'running', ?, ?, ?, ?)""",
                        (bucket_id, len(new_rows), len(replay_rows), cfg.kl_beta, str(cand_dir)),
                    ).lastrowid
                )

            try:
                export_batch_jsonl(new_rows + replay_rows, batch_file, require_reasoning=cfg.require_reasoning)
                peft_out = train_fn(b["hf_repo"], batch_file, cand_dir, b["current_peft_path"], cfg.kl_beta)
                gguf_out = convert_gguf_fn(peft_out, b["hf_repo"], cand_dir / "adapter.gguf")
                score = eval_parity_fn(bucket_id, gguf_out)

                if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0.0 <= score <= 1.0:
                    raise ValueError(f"Invalid parity score: {score!r}")

                if score < float(b["parity_score"]) - float(b["regression_margin"]):
                    shutil.rmtree(cand_dir, ignore_errors=True)
                    with store.connect() as con:
                        con.execute(
                            """UPDATE consolidation_runs
                               SET status='discarded_regression', eval_parity_score=?, finished_at=CURRENT_TIMESTAMP
                               WHERE run_id=?""",
                            (score, run_id),
                        )
                    results[bucket_id] = "discarded_regression"
                else:
                    atomic_write_manifest_pointer(bucket_dir, cand_dir)
                    new_status = "active" if score >= float(b["parity_thresh"]) else "shadow"
                    run_status = "promoted" if new_status == "active" else "kept_shadow"
                    with store.connect() as con:
                        con.execute(
                            """UPDATE adapter_buckets
                               SET status=?, current_peft_path=?, current_gguf_path=?, parity_score=?,
                                   updated_at=CURRENT_TIMESTAMP
                               WHERE bucket_id=?""",
                            (new_status, str(peft_out), str(gguf_out), score, bucket_id),
                        )
                        con.executemany(
                            "UPDATE trajectories SET trained_on=1 WHERE id=?",
                            [(r["id"],) for r in new_rows],
                        )
                        con.execute(
                            """UPDATE consolidation_runs
                               SET status=?, candidate_gguf_path=?, eval_parity_score=?, finished_at=CURRENT_TIMESTAMP
                               WHERE run_id=?""",
                            (run_status, str(gguf_out), score, run_id),
                        )
                    results[bucket_id] = run_status
            except Exception as exc:
                shutil.rmtree(cand_dir, ignore_errors=True)
                with store.connect() as con:
                    con.execute(
                        """UPDATE consolidation_runs
                           SET status='failed', error_message=?, finished_at=CURRENT_TIMESTAMP
                           WHERE run_id=?""",
                        (str(exc), run_id),
                    )
                results[bucket_id] = f"failed:{exc}"
    finally:
        start_inference_fn()

    return results
