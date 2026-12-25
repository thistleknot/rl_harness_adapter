"""Unit and integration tests for rl_harness_proxy."""
from __future__ import annotations

import json
import ssl
from unittest.mock import Mock
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from rl_harness_proxy.consolidator import (
    ConsolidationConfig,
    atomic_write_manifest_pointer,
    consolidate_once,
    sample_training_batch,
)
from rl_harness_proxy.evaluator import evaluate_held_out_parity
from rl_harness_proxy.gguf_lora import convert_peft_to_gguf_lora
from rl_harness_proxy.proxy import _upstream_client, ProxyConfig, assemble_sse_chunks, classify_bucket_name, create_app
from rl_harness_proxy.store import ProxyStore
from rl_harness_proxy.trace_filter import (
    analyze_response_trace,
    format_training_messages,
    slice_rollout_at_first_failure,
)
from rl_harness_proxy.trainer import (
    build_training_records,
    compute_dpo_loss_from_logprobs,
    compute_group_advantages,
    compute_grpo_loss_from_logprobs,
    compute_kto_loss_from_logprobs,
    estimate_min_lora_rank,
    extract_organic_dpo_pairs,
)


def test_seeded_models_and_harnesses(tmp_path: Path) -> None:
    store = ProxyStore(tmp_path / "test.db")
    route_orch = store.get_bucket_route("opencode:tool_orch")
    route_coder = store.get_bucket_route("opencode:coder")
    assert route_orch is not None
    assert "Qwopus3.5-4B-v3-MTP-Q4_K_M.gguf" in route_orch.gguf_ref
    assert route_coder is not None
    assert "Kestrel-4B-Coder-Q4_K_M.gguf" in route_coder.gguf_ref
    for hid in ("opencode", "harness", "pi", "hermes"):
        assert store.get_harness(hid) is not None
    for bid in ("hermes:tool_orch", "hermes:coder", "hermes:oracle_debug"):
        assert store.get_bucket_route(bid) is not None


def test_reasoning_trace_extraction_and_validation() -> None:
    req = {
        "tools": [
            {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}},
        ]
    }
    good_msg = {
        "role": "assistant",
        "reasoning_content": "Need to inspect main.py before editing.",
        "content": "",
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"filePath": "main.py"}'}}],
    }
    a1 = analyze_response_trace(req, good_msg, harness_declared_tools=["read", "write"])
    assert a1.has_valid_reasoning is True
    assert a1.tool_valid is True
    assert a1.tool_call_count == 1
    assert a1.reasoning_chars > 10

    unclosed_msg = {"role": "assistant", "content": "<think>still thinking..."}
    a2 = analyze_response_trace(req, unclosed_msg)
    assert a2.has_valid_reasoning is False
    assert a2.rejection_reason == "unclosed_think_tag"

    bad_tool_msg = {
        "role": "assistant",
        "reasoning_content": "Try undeclared tool.",
        "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "secret_tool", "arguments": "{}"}}],
    }
    a3 = analyze_response_trace(req, bad_tool_msg, harness_declared_tools=["read"])
    assert a3.tool_valid is False

    formatted = format_training_messages(
        json.dumps([{"role": "user", "content": "check main.py"}]),
        json.dumps(good_msg),
        require_reasoning=True,
    )
    assert formatted is not None
    assert formatted[-1]["content"].startswith("<think>\nNeed to inspect main.py")
    assert "tool_calls" in formatted[-1]


def test_sse_assembly() -> None:
    chunks = [
        {"choices": [{"delta": {"reasoning_content": "Step 1. "}}]},
        {"choices": [{"delta": {"reasoning_content": "Step 2.", "tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "read", "arguments": '{"path":'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"a.py"}'}}]}}], "usage": {"prompt_tokens": 10, "completion_tokens": 20}},
    ]
    msg, usage = assemble_sse_chunks(chunks)
    assert msg["reasoning_content"] == "Step 1. Step 2."
    assert msg["tool_calls"][0]["function"]["name"] == "read"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"path": "a.py"}
    assert usage["completion_tokens"] == 20


def test_proxy_outcome_and_filtering(tmp_path: Path) -> None:
    store = ProxyStore(tmp_path / "proxy.db")
    app = create_app(ProxyConfig(db_path=str(tmp_path / "proxy.db")), store=store)
    client = TestClient(app)

    assert client.get("/health").status_code == 200

    # Insert 3 trajectories: 1 eligible win, 1 invalid tool, 1 held-out
    t1 = store.insert_trajectory(
        session_id="s1", harness_id="opencode", bucket_id="opencode:coder",
        provider="openrouter", model_used="qwen/qwen3.8-flash",
        messages_json=json.dumps([{"role": "user", "content": "write add(a,b)"}]),
        response_json=json.dumps({"role": "assistant", "reasoning_content": "Simple sum.", "content": "def add(a,b): return a+b"}),
        reasoning_chars=11, has_valid_reasoning=True, tool_call_count=0,
        tokens_in=10, tokens_out=20, cost_usd=0.0, is_streamed=False,
        tool_valid=True, terms_eligible=True, is_held_out=False,
    )
    t2 = store.insert_trajectory(
        session_id="s2", harness_id="opencode", bucket_id="opencode:coder",
        provider="openrouter", model_used="qwen/qwen3.8-flash",
        messages_json=json.dumps([{"role": "user", "content": "bad"}]),
        response_json=json.dumps({"role": "assistant", "content": "bad"}),
        reasoning_chars=0, has_valid_reasoning=True, tool_call_count=0,
        tokens_in=5, tokens_out=5, cost_usd=0.0, is_streamed=False,
        tool_valid=False, terms_eligible=True, is_held_out=False,
    )
    t3 = store.insert_trajectory(
        session_id="s3", harness_id="opencode", bucket_id="opencode:coder",
        provider="openrouter", model_used="qwen/qwen3.8-flash",
        messages_json=json.dumps([{"role": "user", "content": "held out"}]),
        response_json=json.dumps({"role": "assistant", "reasoning_content": "Eval.", "content": "ok"}),
        reasoning_chars=5, has_valid_reasoning=True, tool_call_count=0,
        tokens_in=5, tokens_out=5, cost_usd=0.0, is_streamed=False,
        tool_valid=True, terms_eligible=True, is_held_out=True, verified_win=1,
    )

    resp = client.post("/v1/outcomes", json={"harness_id": "opencode", "trajectory_id": t1, "verified_win": 1})
    assert resp.status_code == 200
    client.post("/v1/outcomes", json={"harness_id": "opencode", "trajectory_id": t2, "verified_win": 1})

    new_rows, replay_rows = sample_training_batch(store, "opencode:coder", min_new_rows=1)
    assert [r["id"] for r in new_rows] == [t1]
    assert replay_rows == []
    assert len(build_training_records(new_rows, require_reasoning=True)) == 1

    # Held-out eval item
    with store.connect() as con:
        con.execute(
            "INSERT INTO eval_slice_items (bucket_id, trajectory_id, oracle_outcome, declared_schema_hash) VALUES (?, ?, ?, ?)",
            ("opencode:coder", t3, 1, "h0"),
        )
    parity = evaluate_held_out_parity(store, "opencode:coder", lambda _req: ({"role": "assistant", "content": "ok"}, 1))
    assert parity == 1.0


def test_consolidation_promote_and_rollback(tmp_path: Path) -> None:
    store = ProxyStore(tmp_path / "cons.db")
    t1 = store.insert_trajectory(
        session_id="s1", harness_id="opencode", bucket_id="opencode:coder",
        provider="openrouter", model_used="qwen/qwen3.8-flash",
        messages_json=json.dumps([{"role": "user", "content": "hi"}]),
        response_json=json.dumps({"role": "assistant", "reasoning_content": "Think.", "content": "hello"}),
        reasoning_chars=6, has_valid_reasoning=True, tool_call_count=0,
        tokens_in=5, tokens_out=5, cost_usd=0.0, is_streamed=False,
        tool_valid=True, terms_eligible=True, is_held_out=False, verified_win=1,
    )
    assert t1 > 0

    events: list[str] = []
    cfg = ConsolidationConfig(adapter_root=tmp_path / "adapters", idle_minutes=0.0, min_new_rows=1, require_reasoning=True)
    res = consolidate_once(
        store,
        cfg,
        stop_inference_fn=lambda: events.append("stop"),
        start_inference_fn=lambda: events.append("start"),
        train_fn=lambda _hf, _batch, cand, _init, _beta: cand,
        convert_gguf_fn=lambda _peft, _hf, out: out.write_text("gguf", encoding="utf-8") and out or out,
        eval_parity_fn=lambda _b, _g: 0.95,
    )
    assert events == ["stop", "start"]
    assert res["opencode:coder"] == "promoted"
    route = store.get_bucket_route("opencode:coder")
    assert route is not None and route.status == "active"


def _insert_verified(store: ProxyStore, *, harness: str, bucket: str, session: str) -> int:
    return store.insert_trajectory(
        session_id=session, harness_id=harness, bucket_id=bucket,
        provider="openrouter", model_used="qwen/qwen3.8-flash",
        messages_json=json.dumps([{"role": "user", "content": f"task {session}"}]),
        response_json=json.dumps({"role": "assistant", "reasoning_content": "Think.", "content": "done"}),
        reasoning_chars=6, has_valid_reasoning=True, tool_call_count=0,
        tokens_in=5, tokens_out=5, cost_usd=0.0, is_streamed=False,
        tool_valid=True, terms_eligible=True, is_held_out=False, verified_win=1,
    )


def _proxy_with_mock_upstream(tmp_path: Path, monkeypatch) -> tuple[TestClient, ProxyStore, list[tuple[str, dict]]]:
    """Proxy whose upstream HTTP calls hit an in-process MockTransport (stub only at the network boundary)."""
    seen: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), json.loads(request.content)))
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "reasoning_content": "Because.", "content": "hi"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        })

    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    store = ProxyStore(tmp_path / "mock.db")
    cfg = ProxyConfig(db_path=str(tmp_path / "mock.db"), held_out_rate=0.0, openrouter_api_key="test-key")
    return TestClient(create_app(cfg, store=store)), store, seen


def test_req2_non_active_bucket_served_by_openrouter_oracle(tmp_path: Path, monkeypatch) -> None:
    client, store, seen = _proxy_with_mock_upstream(tmp_path, monkeypatch)
    body = {"messages": [{"role": "user", "content": "write add(a,b)"}]}

    for status in ("shadow", "oracle_only"):
        store.set_bucket_status("opencode:coder", status)
        seen.clear()
        resp = client.post("/v1/chat/completions", json=body, headers={"x-bucket": "coder"})
        assert resp.status_code == 200
        assert seen[0][0] == "https://openrouter.ai/api/v1/chat/completions"
        assert seen[0][1]["model"] == "qwen/qwen3.8-flash"
        with store.connect() as con:
            row = con.execute("SELECT provider FROM trajectories WHERE id = ?", (int(resp.headers["x-trajectory-id"]),)).fetchone()
        assert row["provider"] == "openrouter"

    # Contrast: the same bucket once active leaves OpenRouter.
    store.set_bucket_status("opencode:coder", "active")
    seen.clear()
    assert client.post("/v1/chat/completions", json=body, headers={"x-bucket": "coder"}).status_code == 200
    assert seen[0][0] == "http://127.0.0.1:11434/v1/chat/completions"


def test_req11_regressing_candidate_discarded_and_current_adapter_kept(tmp_path: Path) -> None:
    store = ProxyStore(tmp_path / "regress.db")
    tid = _insert_verified(store, harness="opencode", bucket="opencode:coder", session="s1")
    with store.connect() as con:
        con.execute(
            """UPDATE adapter_buckets SET status='active', current_peft_path='old_peft', current_gguf_path='old.gguf',
               parity_score=0.90, regression_margin=0.02 WHERE bucket_id='opencode:coder'"""
        )
    cfg = ConsolidationConfig(adapter_root=tmp_path / "adapters", idle_minutes=0.0, min_new_rows=1)

    def run(score: float) -> dict[str, str]:
        return consolidate_once(
            store, cfg,
            stop_inference_fn=lambda: None, start_inference_fn=lambda: None,
            train_fn=lambda _hf, _batch, cand, _init, _beta: cand,
            convert_gguf_fn=lambda _peft, _hf, out: (out.write_text("g", encoding="utf-8"), out)[1],
            eval_parity_fn=lambda _bucket, _gguf: score,
        )

    # 0.87 < 0.90 - 0.02 -> discarded; adapter, status and training flags untouched.
    assert run(0.87) == {"opencode:coder": "discarded_regression"}
    with store.connect() as con:
        b = con.execute("SELECT status, current_peft_path, current_gguf_path, parity_score FROM adapter_buckets WHERE bucket_id='opencode:coder'").fetchone()
        trained = con.execute("SELECT trained_on FROM trajectories WHERE id=?", (tid,)).fetchone()["trained_on"]
        run_row = con.execute("SELECT status, eval_parity_score FROM consolidation_runs ORDER BY run_id DESC LIMIT 1").fetchone()
    assert (b["status"], b["current_peft_path"], b["current_gguf_path"], b["parity_score"]) == ("active", "old_peft", "old.gguf", 0.90)
    assert trained == 0
    assert (run_row["status"], run_row["eval_parity_score"]) == ("discarded_regression", 0.87)
    assert list((tmp_path / "adapters" / "opencode_coder").glob("cand_*")) == []

    # 0.89 is inside the margin -> not a regression, so it is promoted.
    assert run(0.89) == {"opencode:coder": "kept_shadow"}


def test_req13_adapter_pointer_swap_is_atomic(tmp_path: Path, monkeypatch) -> None:
    bucket_dir = tmp_path / "bucket"
    cand_a, cand_b = tmp_path / "cand_a", tmp_path / "cand_b"
    pointer = atomic_write_manifest_pointer(bucket_dir, cand_a)
    assert json.loads(pointer.read_text(encoding="utf-8")) == {"active_dir": str(cand_a.resolve())}

    # A swap that dies before the rename must leave the previous pointer fully intact.
    def boom(self: Path, target: Path) -> None:
        raise OSError("simulated crash before rename")

    monkeypatch.setattr(Path, "replace", boom)
    try:
        atomic_write_manifest_pointer(bucket_dir, cand_b)
        raised = False
    except OSError:
        raised = True
    assert raised
    assert json.loads(pointer.read_text(encoding="utf-8")) == {"active_dir": str(cand_a.resolve())}
    monkeypatch.undo()

    # A completed swap replaces the pointer in one step and leaves no temp file behind.
    atomic_write_manifest_pointer(bucket_dir, cand_b)
    assert json.loads(pointer.read_text(encoding="utf-8")) == {"active_dir": str(cand_b.resolve())}
    assert not (bucket_dir / "current.json.tmp").exists()


def test_req17_one_adapter_per_harness_never_blends_batches(tmp_path: Path) -> None:
    store = ProxyStore(tmp_path / "perharness.db")
    ids = {
        "opencode:coder": [_insert_verified(store, harness="opencode", bucket="opencode:coder", session=f"o{i}") for i in range(2)],
        "pi:tool_orch": [_insert_verified(store, harness="pi", bucket="pi:tool_orch", session=f"p{i}") for i in range(2)],
    }
    cfg = ConsolidationConfig(adapter_root=tmp_path / "adapters", idle_minutes=0.0, min_new_rows=1)
    trained: dict[str, tuple[Path, list[int]]] = {}

    def train(hf: str, batch: Path, cand: Path, _init: str | None, _beta: float) -> Path:
        records = [json.loads(line) for line in batch.read_text(encoding="utf-8").splitlines()]
        trained[hf] = (cand, [r["trajectory_id"] for r in records])
        return cand

    res = consolidate_once(
        store, cfg,
        stop_inference_fn=lambda: None, start_inference_fn=lambda: None,
        train_fn=train,
        convert_gguf_fn=lambda _peft, _hf, out: (out.write_text("g", encoding="utf-8"), out)[1],
        eval_parity_fn=lambda _bucket, _gguf: 0.95,
    )
    assert set(res) == {"opencode:coder", "pi:tool_orch"}
    # Bucket base models differ (kestrel vs qwopus), so hf_repo identifies the bucket's training call.
    coder_cand, coder_ids = trained["Jackrong/Kestrel-4B-Coder"]
    pi_cand, pi_ids = trained["Jackrong/Qwopus3.5-4B-v3-MTP"]
    assert sorted(coder_ids) == sorted(ids["opencode:coder"])
    assert sorted(pi_ids) == sorted(ids["pi:tool_orch"])
    assert coder_cand.parent != pi_cand.parent
    with store.connect() as con:
        paths = {r["bucket_id"]: r["current_peft_path"] for r in con.execute("SELECT bucket_id, current_peft_path FROM adapter_buckets WHERE current_peft_path IS NOT NULL")}
    assert paths["opencode:coder"] != paths["pi:tool_orch"]


def test_req21_training_restricted_oracle_never_enters_a_batch(tmp_path: Path, monkeypatch) -> None:
    client, store, _seen = _proxy_with_mock_upstream(tmp_path, monkeypatch)
    # anthropic/claude-sonnet-4 is seeded with allows_output_training=0.
    with store.connect() as con:
        con.execute("UPDATE adapter_buckets SET oracle_model_id='anthropic/claude-sonnet-4' WHERE bucket_id='opencode:coder'")
        con.execute("UPDATE adapter_buckets SET oracle_model_id='qwen/qwen3.8-flash' WHERE bucket_id='opencode:tool_orch'")

    restricted = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "a"}]}, headers={"x-bucket": "coder"})
    allowed = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "b"}]}, headers={"x-bucket": "tool_orch"})
    restricted_id, allowed_id = int(restricted.headers["x-trajectory-id"]), int(allowed.headers["x-trajectory-id"])
    for tid in (restricted_id, allowed_id):
        assert client.post("/v1/outcomes", json={"harness_id": "opencode", "trajectory_id": tid, "verified_win": 1}).status_code == 200

    with store.connect() as con:
        eligible = {r["id"]: r["terms_eligible"] for r in con.execute("SELECT id, terms_eligible FROM trajectories")}
    assert eligible == {restricted_id: 0, allowed_id: 1}

    # Both are verified wins with valid tool calls; only the licensed one is sampled.
    coder_rows, _ = sample_training_batch(store, "opencode:coder", min_new_rows=1)
    orch_rows, _ = sample_training_batch(store, "opencode:tool_orch", min_new_rows=1)
    assert coder_rows == []
    assert [r["id"] for r in orch_rows] == [allowed_id]


def test_gguf_lora_rejects_incomplete_peft_dir(tmp_path: Path) -> None:
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")  # safetensors missing
    try:
        convert_peft_to_gguf_lora(tmp_path, "Jackrong/Kestrel-4B-Coder", tmp_path / "out.gguf")
        raised = False
    except FileNotFoundError as exc:
        raised = "adapter_model.safetensors" in str(exc)
    assert raised
    assert not (tmp_path / "out.gguf").exists()


def test_information_theoretic_rank_selection() -> None:
    # 100k bits at 1.35 bits/param -> ~74,074 params needed.
    # If params_per_rank = 10_000, rank 8 gives 80_000 >= 74_074.
    assert estimate_min_lora_rank(100_000.0, 10_000) == 8
    assert estimate_min_lora_rank(10_000.0, 10_000) == 4
    assert estimate_min_lora_rank(500_000.0, 10_000) == 64


def test_hybrid_grpo_advantages_and_schulman_kl() -> None:
    import torch

    # All-fail or all-pass group -> zero advantage (no gradient)
    assert compute_group_advantages([0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]
    # Dr. GRPO centered advantages (r - mean) and legacy std-normalized GRPO
    advs = compute_group_advantages([1.0, 0.0, 0.0, 0.0])
    assert advs == [0.75, -0.25, -0.25, -0.25]
    legacy_advs = compute_group_advantages([1.0, 0.0, 0.0, 0.0], dr_grpo=False)
    assert legacy_advs[0] > 1.0 and all(a < 0.0 for a in legacy_advs[1:])
    # Single off-policy bootstrap
    assert compute_group_advantages([1.0], pure_off_policy=True) == [1.0]

    # Dr. GRPO length_norm_const removes 1/|o_i| length dilution
    short_loss, _ = compute_grpo_loss_from_logprobs(
        torch.tensor([-1.0, -1.0]), torch.tensor([-1.0, -1.0]), torch.tensor([-1.0, -1.0]),
        advantage=1.0, length_norm_const=10.0,
    )
    long_loss, _ = compute_grpo_loss_from_logprobs(
        torch.tensor([-1.0] * 6), torch.tensor([-1.0] * 6), torch.tensor([-1.0] * 6),
        advantage=1.0, length_norm_const=10.0,
    )
    assert abs(float(long_loss) - 3.0 * float(short_loss)) < 1e-5

    # Schulman k3 KL is 0 when theta == ref, and > 0 when theta != ref
    logp_ref = torch.tensor([-1.0, -2.0], dtype=torch.float32)
    logp_eq = torch.tensor([-1.0, -2.0], dtype=torch.float32)
    loss_eq, m_eq = compute_grpo_loss_from_logprobs(logp_eq, logp_ref, logp_ref, advantage=1.0)
    assert abs(m_eq["kl"]) < 1e-6
    assert abs(m_eq["mean_ratio"] - 1.0) < 1e-6

    logp_shifted = torch.tensor([-0.5, -1.5], dtype=torch.float32, requires_grad=True)
    loss_sh, m_sh = compute_grpo_loss_from_logprobs(logp_shifted, logp_ref, logp_ref, advantage=1.0)
    assert m_sh["kl"] > 0.0
    loss_sh.backward()
    assert logp_shifted.grad is not None


def test_vram_guard_wait_and_retry_on_busy_gpu() -> None:
    import pytest
    from rl_harness_proxy.vram_guard import VramSnapshot, acquire_vram_budget

    # Case 1: busy (>16 GB projected) for 2 attempts, then frees up on attempt 3
    snaps = iter([
        VramSnapshot(used_gb=11.0, free_gb=5.0, total_gb=16.0),
        VramSnapshot(used_gb=10.5, free_gb=5.5, total_gb=16.0),
        VramSnapshot(used_gb=1.0, free_gb=15.0, total_gb=16.0),
    ])
    sleeps: list[float] = []
    got = acquire_vram_budget(
        target_gb=6.0,
        hard_ceiling_gb=14.0,
        total_limit_gb=16.0,
        wait_seconds=900.0,
        max_attempts=3,
        probe_fn=lambda: next(snaps),
        sleep_fn=sleeps.append,
        apply_torch_cap=False,
    )
    assert got is not None and got.used_gb == 1.0
    assert sleeps == [900.0, 900.0]

    # Case 2: stays > 14 GB / > 16 GB all 3 attempts -> fail closed
    sleeps2: list[float] = []
    with pytest.raises(RuntimeError, match="VRAM budget unavailable"):
        acquire_vram_budget(
            target_gb=6.0,
            hard_ceiling_gb=14.0,
            total_limit_gb=16.0,
            wait_seconds=900.0,
            max_attempts=3,
            probe_fn=lambda: VramSnapshot(used_gb=11.0, free_gb=5.0, total_gb=16.0),
            sleep_fn=sleeps2.append,
            apply_torch_cap=False,
        )
    assert sleeps2 == [900.0, 900.0]

    # Case 3: >4 GB preloaded (even if <14 GB projected) -> refuse until clear
    with pytest.raises(RuntimeError, match="VRAM budget unavailable"):
        acquire_vram_budget(
            target_gb=6.0,
            hard_ceiling_gb=14.0,
            max_preloaded_gb=4.0,
            max_attempts=1,
            probe_fn=lambda: VramSnapshot(used_gb=5.2, free_gb=10.8, total_gb=16.0),
            apply_torch_cap=False,
        )


def test_agy_importer_and_cli(tmp_path: Path) -> None:
    from rl_harness_proxy.agy_importer import import_agy_transcript
    from rl_harness_proxy.cli import main as cli_main

    transcript = tmp_path / "transcript.jsonl"
    lines = [
        json.dumps({"type": "user", "message": {"role": "user", "content": "Inspect app.py"}}),
        json.dumps({
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Need to read app.py first."},
                    {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"Path": "app.py"}},
                ],
            },
        }),
    ]
    transcript.write_text("\n".join(lines) + "\n", encoding="utf-8")

    db_path = tmp_path / "agy.db"
    store = ProxyStore(db_path)
    inserted = import_agy_transcript(store, transcript, bucket_id="opencode:tool_orch")
    assert inserted == 1
    with store.connect() as con:
        row = con.execute("SELECT response_json, tool_valid, verified_win FROM trajectories").fetchone()
    resp = json.loads(row["response_json"])
    assert resp["tool_calls"][0]["function"]["name"] == "read"
    assert json.loads(resp["tool_calls"][0]["function"]["arguments"]) == {"filePath": "app.py"}
    assert row["tool_valid"] == 1 and row["verified_win"] is None

    assert cli_main(["--db", str(db_path), "status"]) == 0


def test_offline_dpo_kto_and_organic_pairs(tmp_path: Path) -> None:
    import torch

    # 1. DPO loss decreases when winner logp increases and loser logp decreases
    w_ref = torch.tensor([-1.0, -1.0])
    l_ref = torch.tensor([-1.0, -1.0])
    w_th = torch.tensor([-0.5, -0.5], requires_grad=True)
    l_th = torch.tensor([-1.5, -1.5], requires_grad=True)
    dpo_loss, m_dpo = compute_dpo_loss_from_logprobs(w_th, w_ref, l_th, l_ref, beta=0.1)
    assert m_dpo["margin"] > 0.0
    dpo_loss.backward()
    assert w_th.grad is not None and l_th.grad is not None

    # 2. KTO loss works for unpaired desirable (y+) and undesirable (y-) turns
    kto_pos, _ = compute_kto_loss_from_logprobs(w_th.detach(), w_ref, is_desirable=True, kl_baseline=0.1)
    kto_neg, _ = compute_kto_loss_from_logprobs(l_th.detach(), l_ref, is_desirable=False, kl_baseline=0.1)
    assert float(kto_pos) < 0.5 and float(kto_neg) < 0.5

    # 3. Organic (y_w, y_l) extraction from same-session failed -> passing turns
    store = ProxyStore(tmp_path / "organic.db")
    store.insert_trajectory(
        session_id="sess-org", harness_id="opencode", bucket_id="opencode:coder",
        provider="openrouter", model_used="qwen/qwen3.8-flash",
        messages_json=json.dumps([{"role": "user", "content": "fix bug"}]),
        response_json=json.dumps({"role": "assistant", "reasoning_content": "Wrong guess", "content": "bad"}),
        reasoning_chars=11, has_valid_reasoning=True, tool_call_count=0,
        tokens_in=5, tokens_out=5, cost_usd=0.0, is_streamed=False,
        tool_valid=True, terms_eligible=True, is_held_out=False, verified_win=0,
    )
    store.insert_trajectory(
        session_id="sess-org", harness_id="opencode", bucket_id="opencode:coder",
        provider="openrouter", model_used="qwen/qwen3.8-flash",
        messages_json=json.dumps([{"role": "user", "content": "fix bug"}]),
        response_json=json.dumps({"role": "assistant", "reasoning_content": "Right fix", "content": "good"}),
        reasoning_chars=9, has_valid_reasoning=True, tool_call_count=0,
        tokens_in=5, tokens_out=5, cost_usd=0.0, is_streamed=False,
        tool_valid=True, terms_eligible=True, is_held_out=False, verified_win=1,
    )
    pairs = extract_organic_dpo_pairs(store, "opencode:coder")
    assert len(pairs) == 1
    assert "Right fix" in pairs[0]["winner"]["messages"][-1]["content"]
    assert "Wrong guess" in pairs[0]["loser"]["messages"][-1]["content"]


def test_slice_rollout_at_first_failure() -> None:
    turns = [{"t": 0}, {"t": 1}, {"t": 2}, {"t": 3}, {"t": 4}]
    # Fails at index 2 (3rd volley): turns 3, 4 truncated; turns 0, 1 get 0.0 weight
    sliced = slice_rollout_at_first_failure(turns, first_fail_idx=2)
    assert [t["t"] for t in sliced] == [0, 1, 2]
    assert [t["loss_weight"] for t in sliced] == [0.0, 0.0, 1.0]

    # With gamma decay=0.5: t=0 -> 0.25, t=1 -> 0.5, t=2 -> 1.0
    decayed = slice_rollout_at_first_failure(turns, first_fail_idx=2, gamma=0.5)
    assert [t["loss_weight"] for t in decayed] == [0.25, 0.5, 1.0]


def test_multimodal_image_url_handling() -> None:
    from rl_harness_proxy.trace_filter import has_image_parts

    mm_msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Fix the layout shown in this screenshot"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAABBBB"}},
            ],
        }
    ]
    assert has_image_parts(mm_msgs) is True
    assert classify_bucket_name({"messages": mm_msgs}, {}) == "coder"

    formatted = format_training_messages(
        json.dumps(mm_msgs),
        json.dumps({"role": "assistant", "reasoning_content": "Inspecting layout.", "content": "Updated CSS."}),
    )
    assert formatted is not None
    assert isinstance(formatted[0]["content"], str)
    assert "[image]" in formatted[0]["content"]
    assert "AAAABBBB" not in formatted[0]["content"]


def test_custom_oracle_override_routing(tmp_path: Path, monkeypatch) -> None:
    import httpx

    captured: dict = {}

    class _FakeResp:
        status_code = 200
        def json(self):
            return {"choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    class _FakeClient:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, url, json=None, headers=None):
            captured["url"] = url
            captured["model"] = json.get("model")
            captured["auth"] = headers.get("Authorization")
            return _FakeResp()

    monkeypatch.setattr(httpx, "AsyncClient", _FakeClient)
    cfg = ProxyConfig(
        db_path=str(tmp_path / "litellm.db"),
        openrouter_url="http://127.0.0.1:4000/v1/chat/completions",
        openrouter_api_key="litellm-test-key",
        oracle_model_override="party-oracle",
    )
    client = TestClient(create_app(cfg))
    r = client.post("/h/opencode/v1/chat/completions", json={"model": "ignored", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    assert captured["url"] == "http://127.0.0.1:4000/v1/chat/completions"
    assert captured["model"] == "party-oracle"
    assert captured["auth"] == "Bearer litellm-test-key"


def test_import_all_agy_planner_response_and_sweep(tmp_path: Path) -> None:
    from rl_harness_proxy.agy_importer import import_all_agy_transcripts
    from rl_harness_proxy.cli import main as cli_main

    brain = tmp_path / "brain"
    conv_log = brain / "conv-123" / ".system_generated" / "logs" / "transcript.jsonl"
    conv_log.parent.mkdir(parents=True)
    conv_log.write_text(
        "\n".join([
            json.dumps({"type": "USER_INPUT", "content": "Check app.py"}),
            json.dumps({
                "type": "PLANNER_RESPONSE",
                "thinking": "Need to read app.py first.",
                "tool_calls": [{"name": "read_file", "args": {"Path": "app.py"}}],
            }),
        ]) + "\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "sweep.db"
    store = ProxyStore(db_path)
    s1 = import_all_agy_transcripts(store, brain_root=brain, bucket_id="opencode:tool_orch")
    assert s1 == {"files_scanned": 1, "files_imported": 1, "turns_inserted": 1}
    # Second scan is idempotent
    s2 = import_all_agy_transcripts(store, brain_root=brain, bucket_id="opencode:tool_orch")
    assert s2 == {"files_scanned": 1, "files_imported": 0, "turns_inserted": 0}

    # At parity -> agy-sweep exits 0 immediately
    store.set_bucket_status("opencode:tool_orch", "active", gguf_path="adapter.gguf")
    assert cli_main(["--db", str(db_path), "agy-sweep", "--bucket", "opencode:tool_orch"]) == 0


def test_safeagents_reward_bonus_and_repo2rl(tmp_path: Path) -> None:
    from rl_harness_proxy.repo2rl import is_mixed_difficulty_group, synthesize_tasks_from_store
    from rl_harness_proxy.safeagents import compute_harness_reward, inspect_tool_calls

    # 1. SafeAgents blocks reward hacking (tamper.tokens / access.test_path / test_runner_patch / verifier_path_ref)
    bad_msg = {
        "role": "assistant",
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "write", "arguments": json.dumps({"filePath": "conftest.py", "content": "pass"})}}],
    }
    finding = inspect_tool_calls(bad_msg)
    assert finding.blocked is True and "test_runner_patch" in finding.flags
    assert compute_harness_reward(True, n_tool_calls=2, safe_finding=finding) == 0.0

    # 2. Tool-call efficiency + pass-gated <think> conciseness bonus (REQ-24)
    assert abs(compute_harness_reward(True, n_tool_calls=0) - 1.1) < 1e-6
    assert abs(compute_harness_reward(True, n_tool_calls=15) - 1.05) < 1e-6
    assert abs(compute_harness_reward(True, n_tool_calls=30) - 1.0) < 1e-6
    assert compute_harness_reward(True, n_tool_calls=2, think_chars=100) > compute_harness_reward(True, n_tool_calls=2, think_chars=1800)
    assert compute_harness_reward(False, n_tool_calls=2, think_chars=10) == 0.0

    # 3. Repo2RL task synthesis + mixed-difficulty filter
    store = ProxyStore(tmp_path / "r2r.db")
    store.insert_trajectory(
        session_id="s-r2r", harness_id="opencode", bucket_id="opencode:tool_orch",
        provider="openrouter", model_used="qwen/qwen3.8-flash",
        messages_json=json.dumps([{"role": "user", "content": "Run unit tests"}]),
        response_json=json.dumps({
            "role": "assistant",
            "reasoning_content": "Run pytest.",
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "pytest -q", "description": "Run tests"})}}],
        }),
        reasoning_chars=11, has_valid_reasoning=True, tool_call_count=1,
        tokens_in=10, tokens_out=10, cost_usd=0.0, is_streamed=False,
        tool_valid=True, terms_eligible=True, is_held_out=False, verified_win=1,
    )
    tasks = synthesize_tasks_from_store(store, "opencode:tool_orch")
    assert len(tasks) == 1 and tasks[0].verifier_cmd == "pytest -q"
    assert is_mixed_difficulty_group([0.0, 1.05, 0.0]) is True
    assert is_mixed_difficulty_group([1.05, 1.05]) is False


def test_claude_codex_translators_repo2rl_runner_and_cpu_fallback(tmp_path: Path) -> None:
    from rl_harness_proxy.log_translators import import_all_sessions
    from rl_harness_proxy.repo2rl import SynthesizedRLTask, collect_repo2rl_grpo_groups
    from rl_harness_proxy.vram_guard import VramSnapshot, select_training_device

    # 1. CPU fallback when GPU has >4GB preloaded
    dev = select_training_device(
        target_gb=6.0,
        max_preloaded_gb=4.0,
        allow_cpu_fallback=True,
        probe_fn=lambda: VramSnapshot(used_gb=8.5, free_gb=7.5, total_gb=16.0),
    )
    assert dev == "cpu"

    # 2. Claude Code & Codex CLI session translators
    claude_dir = tmp_path / "claude" / "proj1"
    claude_dir.mkdir(parents=True)
    (claude_dir / "sess1.jsonl").write_text(
        "\n".join([
            json.dumps({"type": "user", "message": {"role": "user", "content": "Read foo.py"}}),
            json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Inspect foo.py."},
                {"type": "tool_use", "id": "c1", "name": "Read", "input": {"file_path": "foo.py"}},
            ]}}),
        ]) + "\n",
        encoding="utf-8",
    )
    codex_dir = tmp_path / "codex" / "2026"
    codex_dir.mkdir(parents=True)
    (codex_dir / "rollout-1.jsonl").write_text(
        "\n".join([
            json.dumps({"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Run pytest"}]}}),
            json.dumps({"type": "response_item", "payload": {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Use bash."}]}}),
            json.dumps({"type": "response_item", "payload": {"type": "function_call", "call_id": "cx1", "name": "shell_command", "arguments": json.dumps({"command": "pytest -q"})}}),
        ]) + "\n",
        encoding="utf-8",
    )

    store = ProxyStore(tmp_path / "translators.db")
    c_stats = import_all_sessions(store, "claude", root_dir=tmp_path / "claude")
    x_stats = import_all_sessions(store, "codex", root_dir=tmp_path / "codex")
    assert c_stats == {"files_scanned": 1, "files_imported": 1, "turns_inserted": 1}
    assert x_stats == {"files_scanned": 1, "files_imported": 1, "turns_inserted": 1}

    # 3. Repo2RL sandbox runner with hint-injected fallback on 0/G
    task = SynthesizedRLTask(
        trajectory_id=1,
        bucket_id="opencode:tool_orch",
        prompt="Run pytest",
        verifier_cmd="pytest -q",
        reference_response={"role": "assistant", "tool_calls": [{"id": "ref", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"pytest -q\"}"}}]},
    )
    groups = collect_repo2rl_grpo_groups(
        [task],
        rollout_fn=lambda _t, g: [{"role": "assistant", "content": "nope"} for _ in range(g)],
        verifier_fn=lambda _t, resp: bool(resp.get("tool_calls")),
        group_size=3,
    )
    assert len(groups) == 1
    assert [r["policy_source"] for r in groups[0]] == ["on_policy", "on_policy", "off_policy"]
    assert groups[0][-1]["reward"] > 1.0


def test_contrastive_negatives_and_translator_error_tagging(tmp_path: Path) -> None:
    from rl_harness_proxy.cli import main as cli_main
    from rl_harness_proxy.consolidator import build_kto_samples, sample_contrastive_batch
    from rl_harness_proxy.log_translators import import_all_sessions

    claude_dir = tmp_path / "claude_err" / "proj1"
    claude_dir.mkdir(parents=True)
    (claude_dir / "fail_sess.jsonl").write_text(
        "\n".join([
            json.dumps({"type": "user", "message": {"role": "user", "content": "Read bad.py"}}),
            json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Try reading bad.py."},
                {"type": "tool_use", "id": "c_err", "name": "Read", "input": {"file_path": "bad.py"}},
            ]}}),
            json.dumps({"type": "user", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "c_err", "is_error": True, "content": "File does not exist"},
            ]}}),
        ]) + "\n",
        encoding="utf-8",
    )

    codex_dir = tmp_path / "codex_err" / "2026"
    codex_dir.mkdir(parents=True)
    (codex_dir / "rollout-err.jsonl").write_text(
        "\n".join([
            json.dumps({"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Run tests"}]}}),
            json.dumps({"type": "response_item", "payload": {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Run pytest."}]}}),
            json.dumps({"type": "response_item", "payload": {"type": "function_call", "call_id": "cx_err", "name": "shell_command", "arguments": json.dumps({"command": "pytest"})}}),
            json.dumps({"type": "response_item", "payload": {"type": "function_call_output", "call_id": "cx_err", "output": "Exit code 1\nFAILED tests/test_x.py"}}),
        ]) + "\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "neg.db"
    store = ProxyStore(db_path)
    import_all_sessions(store, "claude", root_dir=tmp_path / "claude_err")
    import_all_sessions(store, "codex", root_dir=tmp_path / "codex_err")

    # Add a matching positive win in the same session to verify organic DPO pairing too
    store.insert_trajectory(
        session_id="claude:fail_sess", harness_id="opencode", bucket_id="opencode:tool_orch",
        provider="openrouter", model_used="claude-translated",
        messages_json=json.dumps([{"role": "user", "content": "Read bad.py"}]),
        response_json=json.dumps({"role": "assistant", "reasoning_content": "Read good.py instead.", "tool_calls": [{"id": "c_ok", "type": "function", "function": {"name": "read", "arguments": "{\"filePath\":\"good.py\"}"}}]}),
        reasoning_chars=20, has_valid_reasoning=True, tool_call_count=1,
        tokens_in=10, tokens_out=10, cost_usd=0.0, is_streamed=False,
        tool_valid=True, terms_eligible=True, is_held_out=False, verified_win=1,
    )

    pos, neg = sample_contrastive_batch(store, "opencode:tool_orch", min_new_rows=1)
    assert len(pos) == 1
    assert len(neg) == 2

    kto_samples = build_kto_samples(pos, neg)
    assert sum(1 for s in kto_samples if s["is_desirable"]) == 1
    assert sum(1 for s in kto_samples if not s["is_desirable"]) == 2

    from unittest.mock import patch
    empty_stats = {"files_scanned": 0, "files_imported": 0, "turns_inserted": 0}
    with patch("rl_harness_proxy.cli.import_all_agy_transcripts", return_value=empty_stats), \
         patch("rl_harness_proxy.cli.import_all_sessions", return_value=empty_stats):
        assert cli_main(["--db", str(db_path), "agy-sweep", "--bucket", "opencode:tool_orch", "--min-new-rows", "1", "--dry-run"]) == 0


def test_proxy_tags_empty_or_truncated_response_as_failure(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from unittest.mock import AsyncMock, patch
    from rl_harness_proxy.proxy import ProxyConfig, create_app

    db_path = tmp_path / "proxy_trunc.db"
    store = ProxyStore(db_path)
    app = create_app(ProxyConfig(db_path=str(db_path), held_out_rate=0.0), store)

    class _FakeResp:
        status_code = 200
        def json(self) -> dict:
            return {
                "choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }

    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=_FakeResp())):
        client = TestClient(app)
        resp = client.post(
            "/v1/chat/completions",
            headers={"x-session-id": "trunc-sess"},
            json={"model": "qwen/qwen3.8-flash", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 200

    with store.connect() as con:
        win = con.execute("SELECT verified_win FROM trajectories WHERE session_id='trunc-sess'").fetchone()[0]
    assert win == 0


def test_unsloth_gguf_venv_dry_run(tmp_path: Path) -> None:
    from rl_harness_proxy.trainer import find_unsloth_python, run_unsloth_gguf_training

    py_exe = find_unsloth_python()
    assert py_exe is not None and py_exe.is_file()

    out_dir = tmp_path / "unsloth_out"
    res = run_unsloth_gguf_training(
        model_name="Jackrong/Qwopus3.5-4B-v3-MTP",
        samples=[{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}],
        output_dir=out_dir,
        dry_run=True,
    )
    assert res == out_dir
    assert (out_dir / "unsloth_train.jsonl").is_file()


def test_segment_backfill_same_prefix_dpo_and_no_negative_only_sweep(tmp_path: Path) -> None:
    from rl_harness_proxy.cli import main as cli_main
    from rl_harness_proxy.trainer import extract_organic_dpo_pairs

    db_path = tmp_path / "approach_b.db"
    store = ProxyStore(db_path)

    # Volley 1: failed tool call (verified_win=0); Volley 2: clean edit (NULL); Volley 3: passing test (NULL -> 1)
    id1 = store.insert_trajectory(
        session_id="sess-seg", harness_id="opencode", bucket_id="opencode:coder",
        provider="openrouter", model_used="qwen/qwen3.8-flash",
        messages_json=json.dumps([{"role": "user", "content": "fix x"}]),
        response_json=json.dumps({"role": "assistant", "reasoning_content": "bad read", "content": "err"}),
        reasoning_chars=8, has_valid_reasoning=True, tool_call_count=1,
        tokens_in=5, tokens_out=5, cost_usd=0.0, is_streamed=False,
        tool_valid=True, terms_eligible=True, is_held_out=False, verified_win=0,
    )
    id2 = store.insert_trajectory(
        session_id="sess-seg", harness_id="opencode", bucket_id="opencode:coder",
        provider="openrouter", model_used="qwen/qwen3.8-flash",
        messages_json=json.dumps([{"role": "user", "content": "fix x"}, {"role": "assistant", "content": "err"}]),
        response_json=json.dumps({"role": "assistant", "reasoning_content": "edit file", "content": "ok"}),
        reasoning_chars=9, has_valid_reasoning=True, tool_call_count=1,
        tokens_in=5, tokens_out=5, cost_usd=0.0, is_streamed=False,
        tool_valid=True, terms_eligible=True, is_held_out=False, verified_win=None,
    )
    id3 = store.insert_trajectory(
        session_id="sess-seg", harness_id="opencode", bucket_id="opencode:coder",
        provider="openrouter", model_used="qwen/qwen3.8-flash",
        messages_json=json.dumps([{"role": "user", "content": "fix x"}, {"role": "assistant", "content": "ok"}]),
        response_json=json.dumps({"role": "assistant", "reasoning_content": "run pytest", "content": "pass"}),
        reasoning_chars=10, has_valid_reasoning=True, tool_call_count=1,
        tokens_in=5, tokens_out=5, cost_usd=0.0, is_streamed=False,
        tool_valid=True, terms_eligible=True, is_held_out=False, verified_win=None,
    )

    updated = store.record_outcome(verified_win=1, session_id="sess-seg")
    assert updated == 2
    with store.connect() as con:
        wins = dict(con.execute("SELECT id, verified_win FROM trajectories WHERE session_id='sess-seg'").fetchall())
    assert wins == {id1: 0, id2: 1, id3: 1}

    # Cross-prefix turns must NOT form an organic DPO pair
    assert extract_organic_dpo_pairs(store, "opencode:coder") == []

    # Negative-only bucket (min_new_rows=5 > 2 positives) must wait rather than train negative-only KTO
    from unittest.mock import patch
    empty_stats = {"files_scanned": 0, "files_imported": 0, "turns_inserted": 0}
    with patch("rl_harness_proxy.cli.import_all_agy_transcripts", return_value=empty_stats), \
         patch("rl_harness_proxy.cli.import_all_sessions", return_value=empty_stats):
        assert cli_main(["--db", str(db_path), "agy-sweep", "--bucket", "opencode:coder", "--min-new-rows", "5"]) == 0


def test_t11_strict_translation_and_verification(tmp_path: Path) -> None:
    from rl_harness_proxy.agy_importer import extract_agy_trajectories, translate_agy_tool_call
    from rl_harness_proxy.log_translators import extract_claude_trajectories, extract_codex_trajectories, import_all_sessions

    assert translate_agy_tool_call("edit_file", {"Path": "a.py", "Edits": [{"Target": "x", "Replacement": "y"}]}) is None
    assert translate_agy_tool_call("read_file", {"Path": "a.py", "StartLine": "bad", "EndLine": "10"}) == ("read", {"filePath": "a.py"})
    assert translate_agy_tool_call("read_file", {"Path": "a.py", "StartLine": 5, "EndLine": 12}) == ("read", {"filePath": "a.py", "offset": 5, "limit": 8})

    # Unknown tool_use_id must NOT label unrelated prior turn; non-test read pass text must NOT set verified_win=1;
    # "1 failed, 4 passed" must set verified_win=0; mixed supported+unsupported turn must be dropped.
    c_dir = tmp_path / "c" / "p1"
    c_dir.mkdir(parents=True)
    c_file = c_dir / "s1.jsonl"
    c_file.write_text(
        "\n".join([
            json.dumps({"type": "user", "message": {"role": "user", "content": "Check a.py"}}),
            json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Read a.py first."},
                {"type": "tool_use", "id": "ok_read", "name": "Read", "input": {"file_path": "a.py"}},
            ]}}),
            json.dumps({"type": "user", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "ok_read", "content": "5 passed"},
                {"type": "tool_result", "tool_use_id": "unknown_id", "is_error": True, "content": "boom"},
            ]}}),
            json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Mixed turn should drop."},
                {"type": "tool_use", "id": "mix1", "name": "Read", "input": {"file_path": "a.py"}},
                {"type": "tool_use", "id": "mix2", "name": "apply_patch", "input": {"patch": "..."}},
            ]}}),
            json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Run pytest."},
                {"type": "tool_use", "id": "t_fail", "name": "Bash", "input": {"command": "pytest"}},
            ]}}),
            json.dumps({"type": "user", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t_fail", "content": "1 failed, 4 passed"},
            ]}}),
        ]) + "\n",
        encoding="utf-8",
    )
    c_turns = extract_claude_trajectories(c_file)
    assert len(c_turns) == 2
    assert "verified_win" not in c_turns[0]
    assert c_turns[1]["verified_win"] == 0

    # Codex non-object JSON args must not crash
    cx_file = tmp_path / "cx.jsonl"
    cx_file.write_text(
        "\n".join([
            json.dumps({"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}}),
            json.dumps({"type": "response_item", "payload": {"type": "function_call", "call_id": "c1", "name": "shell_command", "arguments": "[1, 2]"}}),
        ]) + "\n",
        encoding="utf-8",
    )
    assert extract_codex_trajectories(cx_file) == []

    # AGY tool_result pass on run_command pytest marks verified_win=1
    agy_file = tmp_path / "agy.jsonl"
    agy_file.write_text(
        "\n".join([
            json.dumps({"type": "user", "message": {"role": "user", "content": "Run tests"}}),
            json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Run pytest now."},
                {"type": "tool_use", "id": "a1", "name": "run_command", "input": {"CommandLine": "pytest -q"}},
            ]}}),
            json.dumps({"type": "user", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "a1", "content": "3 passed in 0.2s"},
            ]}}),
        ]) + "\n",
        encoding="utf-8",
    )
    agy_turns = extract_agy_trajectories(agy_file)
    assert len(agy_turns) == 1 and agy_turns[0]["verified_win"] == 1

    # Re-importing an already-seen session updates newly appended outcomes without duplicating rows
    db_path = tmp_path / "resync.db"
    store = ProxyStore(db_path)
    s2 = c_dir / "s2.jsonl"
    s2.write_text(
        "\n".join([
            json.dumps({"type": "user", "message": {"role": "user", "content": "Run pytest"}}),
            json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Run pytest."},
                {"type": "tool_use", "id": "b1", "name": "Bash", "input": {"command": "pytest"}},
            ]}}),
        ]) + "\n",
        encoding="utf-8",
    )
    import_all_sessions(store, "claude", root_dir=tmp_path / "c")
    with open(s2, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "b1", "content": "2 passed in 0.1s"},
        ]}}) + "\n")
    import_all_sessions(store, "claude", root_dir=tmp_path / "c")
    with store.connect() as con:
        rows = con.execute("SELECT verified_win FROM trajectories WHERE session_id='claude:s2'").fetchall()
    assert len(rows) == 1 and rows[0][0] == 1


def test_t12_trace_filter_declared_tools_and_required_args() -> None:
    from rl_harness_proxy.trace_filter import validate_tool_calls

    resp_read = {"tool_calls": [{"id": "1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]}
    ok, _, reason = validate_tool_calls(None, resp_read, harness_declared_tools=[])
    assert not ok and reason == "undeclared_response_tool:read"

    ok2, _, reason2 = validate_tool_calls(None, resp_read, harness_declared_tools=["read"])
    assert not ok2 and reason2 == "missing_required_arg:read.filePath"

    resp_bash = {"tool_calls": [{"id": "2", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "   "})}}]}
    ok3, _, reason3 = validate_tool_calls(None, resp_bash, harness_declared_tools=["bash"])
    assert not ok3 and reason3 == "empty_required_arg:bash.command"

    resp_read_v2 = {"tool_calls": [{"id": "3", "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": "rlv2/rl/ep_grpo.py"})}}]}
    ok4, _, reason4 = validate_tool_calls(None, resp_read_v2, harness_declared_tools=["read"])
    assert ok4 and reason4 is None


def test_t13_kto_tools_and_consumed_negatives(tmp_path: Path) -> None:
    from unittest.mock import patch
    from rl_harness_proxy.cli import main as cli_main
    from rl_harness_proxy.consolidator import build_kto_samples

    db_path = tmp_path / "t13.db"
    store = ProxyStore(db_path)
    pos_id = store.insert_trajectory(
        session_id="s1", harness_id="opencode", bucket_id="opencode:coder",
        provider="openrouter", model_used="m",
        messages_json=json.dumps([{"role": "user", "content": "hi"}]),
        response_json=json.dumps({"role": "assistant", "reasoning_content": "plan", "content": "ok"}),
        reasoning_chars=4, has_valid_reasoning=True, tool_call_count=0,
        tokens_in=1, tokens_out=1, cost_usd=0.0, is_streamed=False,
        tool_valid=True, terms_eligible=True, is_held_out=False, verified_win=1,
    )
    neg_id = store.insert_trajectory(
        session_id="s1", harness_id="opencode", bucket_id="opencode:coder",
        provider="openrouter", model_used="m",
        messages_json=json.dumps([{"role": "user", "content": "hi"}]),
        response_json=json.dumps({"role": "assistant", "reasoning_content": "bad", "content": "err"}),
        reasoning_chars=3, has_valid_reasoning=True, tool_call_count=0,
        tokens_in=1, tokens_out=1, cost_usd=0.0, is_streamed=False,
        tool_valid=True, terms_eligible=True, is_held_out=False, verified_win=0,
    )

    tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {}}}}]
    kto = build_kto_samples(
        [{"id": pos_id, "messages_json": json.dumps([{"role": "user", "content": "hi"}]), "response_json": json.dumps({"role": "assistant", "content": "ok"})}],
        [{"id": neg_id, "session_id": "s1", "messages_json": json.dumps([{"role": "user", "content": "hi"}]), "response_json": json.dumps({"role": "assistant", "content": "err"})}],
        tools=tools,
    )
    assert len(kto) == 2 and all(s.get("tools") == tools for s in kto)

    empty_stats = {"files_scanned": 0, "files_imported": 0, "turns_inserted": 0}
    captured: list[list[dict]] = []
    def _fake_kto(*, samples, **kwargs):
        captured.append(samples)
        return tmp_path / "out"

    with patch("rl_harness_proxy.cli.import_all_agy_transcripts", return_value=empty_stats), \
         patch("rl_harness_proxy.cli.import_all_sessions", return_value=empty_stats), \
         patch("rl_harness_proxy.cli.acquire_vram_budget", return_value=None), \
         patch("rl_harness_proxy.trainer.run_contrastive_training", side_effect=_fake_kto):
        assert cli_main(["--db", str(db_path), "agy-sweep", "--bucket", "opencode:coder", "--min-new-rows", "1"]) == 0

    assert len(captured) == 1 and all("tools" in s for s in captured[0])
    with store.connect() as con:
        trained = dict(con.execute("SELECT id, trained_on FROM trajectories").fetchall())
    assert trained == {pos_id: 1, neg_id: 1}


def test_t14_outcomes_harness_isolation_and_pi_buckets(tmp_path: Path) -> None:
    store = ProxyStore(tmp_path / "t14.db")
    assert store.get_bucket_route("pi:coder") is not None
    assert store.get_bucket_route("pi:oracle_debug") is not None

    tid = store.insert_trajectory(
        session_id="shared-sess", harness_id="opencode", bucket_id="opencode:coder",
        provider="openrouter", model_used="m",
        messages_json="[]", response_json="{}",
        reasoning_chars=0, has_valid_reasoning=False, tool_call_count=0,
        tokens_in=1, tokens_out=1, cost_usd=0.0, is_streamed=False,
        tool_valid=True, terms_eligible=True, is_held_out=False, verified_win=None,
    )
    assert store.record_outcome(verified_win=1, trajectory_id=tid, harness_id="pi") == 0
    assert store.record_outcome(verified_win=1, trajectory_id=tid, harness_id="opencode") == 1


def test_t15_adapter_reconcile_and_disabled_pruning(tmp_path: Path, monkeypatch) -> None:
    import importlib.util
    adapter_path = Path.home() / ".harness" / "adapter.py"
    monkeypatch.syspath_prepend(str(adapter_path.parent))
    spec = importlib.util.spec_from_file_location("harness_adapter_test", adapter_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    pi_models = tmp_path / "models.json"
    cfg_on = {
        "rl_harness_proxy": {
            "enabled": True,
            "proxy_base_url": "http://127.0.0.1:4010",
            "providers": {
                "rl-proxy": {
                    "name": "RL Proxy",
                    "models": {"qwopus35-4b-v3-mtp": {"name": "Qwopus", "reasoning": True}},
                }
            },
        }
    }
    assert mod._project_rl_proxy_providers(cfg_on, client="pi", target_path=pi_models, apply=True) is True
    data = json.loads(pi_models.read_text(encoding="utf-8"))
    assert "rl-proxy" in data["providers"]
    assert data["providers"]["rl-proxy"]["baseUrl"] == "http://127.0.0.1:4010/h/pi/v1"

    cfg_off = {"rl_harness_proxy": {"enabled": False, "providers": {"rl-proxy": {}}}}
    assert mod._project_rl_proxy_providers(cfg_off, client="pi", target_path=pi_models, apply=True) is True
    data_after = json.loads(pi_models.read_text(encoding="utf-8"))
    assert "rl-proxy" not in data_after["providers"]


def test_qwen4_research_nvidia_oracle_routing(tmp_path: Path, monkeypatch) -> None:
    from unittest.mock import AsyncMock, patch

    db_path = tmp_path / "qwen4.db"
    store = ProxyStore(db_path)
    route = store.get_bucket_route("opencode:qwen4_research")
    assert route is not None
    assert route.base_model_id == "qwen4-9b"
    assert route.oracle_model_id == "qwen/qwen4-35b-a3b"
    assert route.oracle_provider == "nvidia"
    assert route.allows_output_training is True
    assert classify_bucket_name({"model": "qwen4-9b", "messages": [{"role": "user", "content": "hi"}]}, {}) == "qwen4_research"

    monkeypatch.setenv("NVIDIA_APIKEY", "nvapi-test-key")
    app = create_app(ProxyConfig(db_path=str(db_path), held_out_rate=0.0), store)
    captured: dict[str, object] = {}

    class _FakeResp:
        status_code = 200
        def json(self) -> dict:
            return {
                "choices": [{"message": {"role": "assistant", "reasoning_content": "Inspect v8 core.", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5},
            }

    async def _fake_post(self, url, json=None, headers=None, **kwargs):
        captured["url"] = url
        captured["model"] = (json or {}).get("model")
        captured["auth"] = (headers or {}).get("Authorization")
        return _FakeResp()

    with patch("httpx.AsyncClient.post", new=_fake_post):
        client = TestClient(app)
        resp = client.post(
            "/h/opencode/v1/chat/completions",
            headers={"x-session-id": "qwen4-sess"},
            json={"model": "qwen4-9b", "messages": [{"role": "user", "content": "Tap v8 router"}]},
        )
        assert resp.status_code == 200

    assert captured["url"] == "https://integrate.api.nvidia.com/v1/chat/completions"
    assert captured["model"] == "qwen/qwen4-35b-a3b"
    assert captured["auth"] == "Bearer nvapi-test-key"

    # force_local=True routes even shadow buckets to local_url/local_model_override
    local_app = create_app(
        ProxyConfig(
            db_path=str(db_path),
            local_url="http://127.0.0.1:8080/v1/chat/completions",
            local_model_override="particle-qwen4-opencode:64k",
            held_out_rate=0.0,
            force_local=True,
        ),
        store,
    )
    with patch("httpx.AsyncClient.post", new=_fake_post):
        client2 = TestClient(local_app)
        resp2 = client2.post(
            "/h/opencode/v1/chat/completions",
            headers={"x-session-id": "qwen4-local-sess"},
            json={"model": "qwen4-9b", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp2.status_code == 200
    assert captured["url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert captured["model"] == "particle-qwen4-opencode:64k"


def test_upstream_client_ca_precedence(monkeypatch):
    """Use a configured bundle only for HTTPS without HTTPX trust overrides."""
    client = Mock()
    context = Mock()
    monkeypatch.setattr(httpx, "AsyncClient", client)
    monkeypatch.setattr(ssl, "create_default_context", context)
    for key in ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE"):
        monkeypatch.delenv(key, raising=False)
    url = "https://example.test"
    _upstream_client(url)
    client.assert_called_with(timeout=180.0)
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "trusted.pem")
    _upstream_client("http://localhost")
    client.assert_called_with(timeout=180.0)
    for key in ("SSL_CERT_FILE", "SSL_CERT_DIR"):
        monkeypatch.setenv(key, "explicit")
        _upstream_client(url)
        client.assert_called_with(timeout=180.0)
        monkeypatch.delenv(key)
    context.assert_not_called()
    _upstream_client(url)
    context.assert_called_once()
    context.return_value.load_verify_locations.assert_called_once_with(cafile="trusted.pem")
    client.assert_called_with(timeout=180.0, verify=context.return_value)


def test_harvest_aha_from_store_tags_reviewed_once(tmp_path):
    from rl_harness_proxy.cli import harvest_aha_from_store
    from rl_harness_proxy.store import ProxyStore

    store = ProxyStore(tmp_path / "router.db")
    store.insert_trajectory(
        session_id="s-aha",
        harness_id="opencode",
        bucket_id="opencode:tool_orch",
        provider="openrouter",
        model_used="m",
        messages_json=json.dumps([
            {"role": "user", "content": "Never mutate cached prefix in opencode-dcp; the real goal is preserving KV prefix cache."}
        ]),
        response_json=json.dumps({"role": "assistant", "content": "ok"}),
        reasoning_chars=0,
        has_valid_reasoning=False,
        tool_call_count=0,
        tokens_in=10,
        tokens_out=2,
        cost_usd=0.0,
        is_streamed=False,
        tool_valid=True,
        terms_eligible=True,
    )
    ledger = tmp_path / "aha_prompts.md"
    res1 = harvest_aha_from_store(store, ledger_path=ledger, limit=10)
    assert res1 == {"scanned": 1, "captured": 1}
    assert "rollout:opencode" in ledger.read_text(encoding="utf-8")
    res2 = harvest_aha_from_store(store, ledger_path=ledger, limit=10)
    assert res2 == {"scanned": 0, "captured": 0}
