"""NavRSI bounded pilot-then-full-search harness optimization loop (arXiv:2612.25663)."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from rl_harness_proxy.nav_skill import HookRecord, NavSkill
from rl_harness_proxy.pareto import (
    DirectionSpec,
    HarnessCandidate,
    compute_hypervolume,
    compute_improvement,
    fit_normalization,
    pareto_frontier,
    select_directions,
)
from rl_harness_proxy.store import ProxyStore

HOOK_SLOTS: tuple[str, ...] = ("h_sys", "h_ctx", "h_pre", "h_post", "h_fin")


@dataclass(frozen=True)
class HarnessVariant:
    """Proposed hook-level harness variant before/after evaluation."""
    variant_id: str
    parent_id: str
    hook_name: str
    summary: str
    hooks: dict[str, str]


@dataclass(frozen=True)
class NavRSIResult:
    """Output of a bounded NavRSI search run."""
    archive: list[HarnessCandidate]
    frontier: list[HarnessCandidate]
    skill: NavSkill
    hypervolume: float
    val_scores: dict[str, dict[str, float]]


def objectives_from_store(store: ProxyStore, bucket_id: str, *, limit: int = 200) -> dict[str, float]:
    """Compute the 4D NavRSI objective vector from logged ProxyStore trajectories."""
    with store.connect() as con:
        rows = con.execute(
            """SELECT verified_win, tool_valid, tokens_in, tokens_out, tool_call_count
               FROM trajectories
               WHERE bucket_id = ?
               ORDER BY id DESC LIMIT ?""",
            (bucket_id, limit),
        ).fetchall()
    if not rows:
        return {"win_rate": 0.0, "safety_rate": 0.0, "neg_tokens": 0.0, "neg_tool_calls": 0.0}
    n = len(rows)
    wins = sum(1 for r in rows if r["verified_win"] == 1)
    safe = sum(1 for r in rows if r["tool_valid"] == 1)
    avg_tokens = sum(int(r["tokens_in"] or 0) + int(r["tokens_out"] or 0) for r in rows) / n
    avg_tools = sum(int(r["tool_call_count"] or 0) for r in rows) / n
    return {
        "win_rate": wins / n,
        "safety_rate": safe / n,
        "neg_tokens": -avg_tokens,
        "neg_tool_calls": -avg_tools,
    }


def run_navrsi_search(
    *,
    initial_harnesses: list[HarnessVariant],
    search_dataset: list[Any],
    val_dataset: list[Any],
    eval_fn: Callable[[HarnessVariant, list[Any]], dict[str, float]],
    propose_fn: Callable[[DirectionSpec, NavSkill, int], list[HarnessVariant]],
    rounds: int = 2,
    slots: int = 2,
    n_variants: int = 2,
    pilot_size: int = 8,
    seed: int = 0,
    skill_path: str | Path | None = None,
    autofa_diagnoses: list[dict[str, Any]] | None = None,
) -> NavRSIResult:
    """Run Algorithm 1 (NavRSI) over harness hook variants with pilot -> search -> val gating."""
    if not initial_harnesses:
        raise ValueError("initial_harnesses must be non-empty")

    rng = random.Random(seed)
    skill = NavSkill.load(skill_path) if skill_path else NavSkill()
    variants_by_id: dict[str, HarnessVariant] = {h.variant_id: h for h in initial_harnesses}
    archive: list[HarnessCandidate] = [
        HarnessCandidate(
            variant_id=h.variant_id,
            objectives=eval_fn(h, search_dataset),
            parent_id=h.parent_id,
            hooks=dict(h.hooks),
        )
        for h in initial_harnesses
    ]
    norm = fit_normalization(archive)

    for r_idx in range(1, rounds + 1):
        frontier = pareto_frontier(archive, norm)
        directions = select_directions(frontier, norm, slots=slots)
        pilot = rng.sample(search_dataset, min(pilot_size, len(search_dataset))) if search_dataset else []
        parent_pilot_cache: dict[str, dict[str, float]] = {}
        round_records: list[HookRecord] = []

        for d in directions:
            parent_var = variants_by_id[d.parent_id]
            if d.parent_id not in parent_pilot_cache:
                parent_pilot_cache[d.parent_id] = eval_fn(parent_var, pilot)
            parent_pilot_obj = parent_pilot_cache[d.parent_id]

            proposed = propose_fn(d, skill, n_variants)
            scored: list[tuple[HarnessVariant, dict[str, float], bool, float]] = []
            for var in proposed:
                variants_by_id[var.variant_id] = var
                p_obj = eval_fn(var, pilot)
                eligible, imp = compute_improvement(
                    p_obj, parent_pilot_obj, d.target_objectives, norm, tolerances=d.tolerances
                )
                scored.append((var, p_obj, eligible, imp))

            eligible_scored = [item for item in scored if item[2]]
            winner = max(eligible_scored, key=lambda x: x[3]) if eligible_scored else None

            for var, p_obj, eligible, _ in scored:
                is_win = winner is not None and var.variant_id == winner[0].variant_id
                deltas = {k: p_obj.get(k, 0.0) - parent_pilot_obj.get(k, 0.0) for k in d.target_objectives}
                round_records.append(
                    HookRecord(
                        round_idx=r_idx,
                        role=d.role,
                        target_objectives=list(d.target_objectives),
                        hook_name=var.hook_name,
                        summary=var.summary,
                        deltas=deltas,
                        accepted=is_win and eligible,
                    )
                )

            if winner is not None:
                win_var = winner[0]
                full_obj = eval_fn(win_var, search_dataset)
                archive.append(
                    HarnessCandidate(
                        variant_id=win_var.variant_id,
                        objectives=full_obj,
                        parent_id=win_var.parent_id,
                        hooks=dict(win_var.hooks),
                    )
                )

        skill.update(round_records, autofa_diagnoses=autofa_diagnoses if r_idx == 1 else None)

    final_frontier = pareto_frontier(archive, norm)
    val_scores = {
        c.variant_id: eval_fn(variants_by_id[c.variant_id], val_dataset)
        for c in final_frontier
    }
    if skill_path:
        skill.save(skill_path)

    return NavRSIResult(
        archive=archive,
        frontier=final_frontier,
        skill=skill,
        hypervolume=compute_hypervolume(final_frontier, norm),
        val_scores=val_scores,
    )


def save_navrsi_summary(result: NavRSIResult, out_path: str | Path) -> Path:
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "hypervolume": round(result.hypervolume, 4),
        "archive_size": len(result.archive),
        "frontier_ids": [c.variant_id for c in result.frontier],
        "val_scores": result.val_scores,
        "retained_hooks": len(result.skill.retained),
        "abandoned_hooks": len(result.skill.abandoned),
    }
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dest
