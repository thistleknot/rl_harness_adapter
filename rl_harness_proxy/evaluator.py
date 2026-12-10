"""Leak-free held-out parity evaluator (REQ-10, REQ-20)."""
from __future__ import annotations

import json
from typing import Callable

from rl_harness_proxy.store import ProxyStore
from rl_harness_proxy.trace_filter import validate_tool_calls


def evaluate_held_out_parity(
    store: ProxyStore,
    bucket_id: str,
    predict_fn: Callable[[dict], tuple[dict, int]],
) -> float:
    """Score a candidate adapter on pinned held-out EvalSliceItems.

    predict_fn(request_payload) -> (assistant_message_dict, verifier_outcome_0_or_1).
    Parity = fraction of held-out turns where tool call parses against declared schema
    AND verifier outcome equals oracle_outcome (REQ-20).
    """
    with store.connect() as con:
        rows = con.execute(
            """SELECT e.id, e.oracle_outcome, t.messages_json, h.declared_tools_json
               FROM eval_slice_items e
               JOIN trajectories t ON e.trajectory_id = t.id
               JOIN harness_configs h ON t.harness_id = h.harness_id
               WHERE e.bucket_id = ? AND t.is_held_out = 1 AND t.trained_on = 0""",
            (bucket_id,),
        ).fetchall()

    if not rows:
        raise ValueError(f"No leak-free held-out eval items for bucket {bucket_id}")

    passed = 0
    for row in rows:
        req_payload = {"messages": json.loads(row["messages_json"])}
        declared_tools = json.loads(row["declared_tools_json"] or "[]")
        assistant_msg, outcome = predict_fn(req_payload)
        tool_ok, _, _ = validate_tool_calls(None, assistant_msg, harness_declared_tools=declared_tools)
        if tool_ok and outcome == row["oracle_outcome"]:
            passed += 1

    return passed / len(rows)
