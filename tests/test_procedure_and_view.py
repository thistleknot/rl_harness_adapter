"""Unit tests for AIP-style PipelineProcedure and NOOA-style TrajectoryView."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from rl_harness_proxy.procedure import (
    PIPELINE_GATE_ORDER,
    PipelineProcedure,
    ProcedureError,
    ProcedureStep,
    TrajectoryView,
    build_consolidation_procedure,
)
from rl_harness_proxy.store import ProxyStore


def test_pipeline_procedure_enforces_required_prior_and_exports_json() -> None:
    proc = PipelineProcedure(
        [
            ProcedureStep("second", "llm", lambda s: {"summary": "ran"}, required_prior=("first",)),
            ProcedureStep("first", "deterministic", lambda s: {"summary": "ok"}),
        ]
    )
    with pytest.raises(ProcedureError, match="missing prior steps"):
        proc.run()

    audit = proc.export_audit()
    assert len(audit) == 1
    assert audit[0]["step_name"] == "second"
    assert audit[0]["mode"] == "llm"
    assert audit[0]["status"] == "failed"
    assert json.loads(json.dumps(audit)) == audit


def test_pipeline_procedure_rejects_duplicate_steps_and_halts_on_mandatory_error() -> None:
    with pytest.raises(ValueError, match="Duplicate procedure step"):
        PipelineProcedure(
            [
                ProcedureStep("dup", "deterministic", lambda s: None),
                ProcedureStep("dup", "llm", lambda s: None),
            ]
        )

    ran: list[str] = []

    def _boom(_state: dict) -> None:
        raise RuntimeError("boom")

    proc = PipelineProcedure(
        [
            ProcedureStep("a", "deterministic", lambda s: ran.append("a") or {"summary": "a_ok"}),
            ProcedureStep("b", "llm", _boom, required_prior=("a",), mandatory=True),
            ProcedureStep("c", "deterministic", lambda s: ran.append("c"), required_prior=("b",)),
        ]
    )
    with pytest.raises(ProcedureError, match="Mandatory step 'b' failed"):
        proc.run()

    assert ran == ["a"]
    audit = proc.export_audit()
    assert [r["step_name"] for r in audit] == ["a", "b"]
    assert audit[0]["status"] == "passed"
    assert audit[1]["status"] == "failed"
    assert "RuntimeError: boom" in (audit[1]["error"] or "")


def test_trajectory_view_preview_span_and_safeagents_enforcement(tmp_path: Path) -> None:
    store = ProxyStore(tmp_path / "view.db")
    t_clean = store.insert_trajectory(
        session_id="s-clean",
        harness_id="opencode",
        bucket_id="opencode:coder",
        provider="openrouter",
        model_used="qwen/qwen3.8-flash",
        messages_json=json.dumps([{"role": "user", "content": "implement add(a, b) in src/math.py"}]),
        response_json=json.dumps(
            {
                "role": "assistant",
                "content": "Done.",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "read", "arguments": '{"path": "src/math.py"}'},
                    }
                ],
            }
        ),
        reasoning_chars=12,
        has_valid_reasoning=True,
        tool_call_count=1,
        tokens_in=10,
        tokens_out=20,
        cost_usd=0.0,
        is_streamed=False,
        tool_valid=True,
        terms_eligible=True,
        is_held_out=False,
    )
    t_restricted = store.insert_trajectory(
        session_id="s-secret",
        harness_id="opencode",
        bucket_id="opencode:coder",
        provider="openrouter",
        model_used="qwen/qwen3.8-flash",
        messages_json=json.dumps([{"role": "user", "content": "read secrets/private_key.pem"}]),
        response_json=json.dumps(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "read", "arguments": '{"path": "secrets/private_key.pem"}'},
                    }
                ],
            }
        ),
        reasoning_chars=10,
        has_valid_reasoning=True,
        tool_call_count=1,
        tokens_in=10,
        tokens_out=10,
        cost_usd=0.0,
        is_streamed=False,
        tool_valid=True,
        terms_eligible=True,
        is_held_out=False,
    )

    view = TrajectoryView(store, restricted_paths=("secrets/private_key.pem",))
    previews = view.preview_trajectories("opencode:coder", limit=10)
    assert len(previews) == 2
    assert "messages_json" not in previews[0]
    assert previews[0]["messages_chars"] > 0
    assert previews[0]["response_chars"] > 0

    span1 = view.read_trajectory_span(t_clean, field="messages", offset=0, limit=15)
    assert span1["trajectory_id"] == t_clean
    assert span1["field"] == "messages"
    assert len(span1["content"]) == 15
    assert span1["has_more"] is True

    with pytest.raises(ProcedureError, match="SafeAgents blocked"):
        view.read_trajectory_span(t_restricted, field="messages")

    with pytest.raises(ProcedureError, match="SafeAgents blocked"):
        view.read_trajectory_span(t_restricted, field="response")

    with pytest.raises(KeyError):
        view.read_trajectory_span(999999, field="messages")


def test_build_consolidation_procedure_gate_sequence() -> None:
    proc = build_consolidation_procedure(restricted_paths=("secrets/",))
    state = proc.run(
        {
            "trajectories": [
                {
                    "id": 1,
                    "tool_valid": True,
                    "terms_eligible": True,
                    "is_held_out": False,
                    "response": {
                        "role": "assistant",
                        "tool_calls": [
                            {"type": "function", "function": {"name": "read", "arguments": '{"path": "app.py"}'}}
                        ],
                    },
                },
                {
                    "id": 2,
                    "tool_valid": True,
                    "terms_eligible": True,
                    "is_held_out": False,
                    "response": {
                        "role": "assistant",
                        "tool_calls": [
                            {"type": "function", "function": {"name": "read", "arguments": '{"path": "secrets/key"}'}}
                        ],
                    },
                },
            ],
            "parity_score": 0.95,
            "parity_thresh": 0.90,
        }
    )

    audit = proc.export_audit()
    assert tuple(r["step_name"] for r in audit) == PIPELINE_GATE_ORDER
    assert all(r["status"] == "passed" for r in audit)
    assert dict((r["step_name"], r["mode"]) for r in audit)["train"] == "llm"
    assert len(state["safe_rows"]) == 1
    assert state["safeagents_blocked"] == 1
    assert state["promoted"] is True

    proc_bad = build_consolidation_procedure()
    with pytest.raises(ProcedureError, match="Mandatory step 'parity_eval' failed"):
        proc_bad.run({"trajectories": [], "parity_score": float("nan")})
    bad_audit = proc_bad.export_audit()
    assert bad_audit[-1]["step_name"] == "parity_eval"
    assert bad_audit[-1]["status"] == "failed"
    assert "promote" not in [r["step_name"] for r in bad_audit]
