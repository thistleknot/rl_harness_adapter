"""CPU-only unit tests for NavRSI multi-objective harness optimization (T17-T20)."""
from __future__ import annotations

import json
from pathlib import Path

from rl_harness_proxy.cli import main as cli_main
from rl_harness_proxy.harness_search import (
    HarnessVariant,
    objectives_from_store,
    run_navrsi_search,
    save_navrsi_summary,
)
from rl_harness_proxy.nav_skill import HookRecord, NavSkill
from rl_harness_proxy.pareto import (
    HarnessCandidate,
    compute_hypervolume,
    compute_improvement,
    fit_normalization,
    pareto_frontier,
    select_directions,
)
from rl_harness_proxy.store import ProxyStore


def test_pareto_frontier_hypervolume_and_directions() -> None:
    a = HarnessCandidate("h0", {"win_rate": 0.8, "safety_rate": 0.9, "neg_tokens": -500.0, "neg_tool_calls": -4.0})
    b = HarnessCandidate("h1", {"win_rate": 0.6, "safety_rate": 1.0, "neg_tokens": -200.0, "neg_tool_calls": -2.0})
    dom = HarnessCandidate("h_dom", {"win_rate": 0.5, "safety_rate": 0.8, "neg_tokens": -600.0, "neg_tool_calls": -5.0})

    norm = fit_normalization([a, b, dom])
    frontier = pareto_frontier([a, b, dom], norm)
    assert {c.variant_id for c in frontier} == {"h0", "h1"}

    hv = compute_hypervolume(frontier, norm, samples=512, seed=0)
    assert 0.0 < hv <= 1.0

    dirs = select_directions(frontier, norm, slots=2)
    assert len(dirs) == 2
    assert dirs[0].role == "exploit" and dirs[1].role == "explore"

    # Non-target regression beyond tolerance must fail eligibility
    ok_bad, _ = compute_improvement(
        {"win_rate": 0.9, "safety_rate": 0.5, "neg_tokens": -500.0, "neg_tool_calls": -4.0},
        a.objectives,
        ("win_rate",),
        norm,
        tolerances={"safety_rate": 0.05, "neg_tokens": 0.05, "neg_tool_calls": 0.05},
    )
    assert ok_bad is False

    ok_good, imp = compute_improvement(
        {"win_rate": 0.9, "safety_rate": 0.9, "neg_tokens": -500.0, "neg_tool_calls": -4.0},
        a.objectives,
        ("win_rate",),
        norm,
    )
    assert ok_good is True and imp > 0.0


def test_nav_skill_persistence_and_autofa_update(tmp_path: Path) -> None:
    skill = NavSkill()
    skill.update(
        [
            HookRecord(1, "exploit", ["win_rate"], "h_sys", "Pin test command", {"win_rate": 0.15}, True),
            HookRecord(1, "explore", ["neg_tokens"], "h_ctx", "Drop schema", {"neg_tokens": -0.2}, False),
        ],
        autofa_diagnoses=[{"category": "premature_stop", "summary": "Require pytest summary before stop"}],
    )
    guidance = skill.render_guidance(("win_rate",))
    assert "Pin test command" in guidance
    assert "Drop schema" in guidance
    assert "AutoFA:premature_stop" in guidance

    p = skill.save(tmp_path / "nav_skill.json")
    loaded = NavSkill.load(p)
    assert len(loaded.retained) == 1 and len(loaded.abandoned) == 1
    assert loaded.hypotheses == skill.hypotheses


def test_navrsi_search_round_and_cli_store_objectives(tmp_path: Path) -> None:
    db_path = tmp_path / "nav.db"
    store = ProxyStore(db_path)
    store.insert_trajectory(
        session_id="s1", harness_id="opencode", bucket_id="opencode:qwen4_research",
        provider="openrouter", model_used="qwen/qwen4-35b-a3b",
        messages_json="[]", response_json="{}", reasoning_chars=10,
        has_valid_reasoning=True, tool_call_count=2, tokens_in=100, tokens_out=50,
        cost_usd=0.0, is_streamed=False, tool_valid=True, terms_eligible=True, verified_win=1,
    )
    obj = objectives_from_store(store, "opencode:qwen4_research")
    assert obj["win_rate"] == 1.0 and obj["safety_rate"] == 1.0
    assert obj["neg_tokens"] == -150.0 and obj["neg_tool_calls"] == -2.0
    assert cli_main(["--db", str(db_path), "nav-rsi", "--bucket", "opencode:qwen4_research", "--dry-run"]) == 0

    h0 = HarnessVariant("base_0", "base_0", "h_sys", "baseline", {"h_sys": "default"})
    h1 = HarnessVariant("base_1", "base_1", "h_ctx", "concise", {"h_ctx": "short"})

    scores_table = {
        "base_0": {"win_rate": 0.6, "safety_rate": 0.9, "neg_tokens": -400.0, "neg_tool_calls": -4.0},
        "base_1": {"win_rate": 0.5, "safety_rate": 1.0, "neg_tokens": -200.0, "neg_tool_calls": -2.0},
    }

    def _eval(var: HarnessVariant, dataset: list[int]) -> dict[str, float]:
        return scores_table[var.variant_id]

    counter = {"n": 0}

    def _propose(d, skill, n_v):
        out = []
        for _ in range(n_v):
            counter["n"] += 1
            vid = f"var_{counter['n']}"
            parent_s = scores_table[d.parent_id]
            # First variant improves target, second regresses safety
            if counter["n"] % 2 == 1:
                scores_table[vid] = {**parent_s, d.target_objectives[0]: parent_s[d.target_objectives[0]] + 0.2}
            else:
                scores_table[vid] = {**parent_s, "safety_rate": 0.1}
            out.append(HarnessVariant(vid, d.parent_id, "h_sys", f"edit_{vid}", {"h_sys": vid}))
        return out

    res = run_navrsi_search(
        initial_harnesses=[h0, h1],
        search_dataset=[1, 2, 3, 4],
        val_dataset=[5, 6],
        eval_fn=_eval,
        propose_fn=_propose,
        rounds=1,
        slots=2,
        n_variants=2,
        pilot_size=2,
        skill_path=tmp_path / "skill.json",
    )
    assert len(res.archive) == 4
    assert len(res.skill.retained) == 2 and len(res.skill.abandoned) == 2
    summary_file = save_navrsi_summary(res, tmp_path / "summary.json")
    assert json.loads(summary_file.read_text(encoding="utf-8"))["archive_size"] == 4
