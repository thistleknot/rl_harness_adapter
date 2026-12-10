"""Repo2RLEnvs-style task synthesizer from verified agy/opencode session logs.

Extracts (prompt, verifier_command, reference_response) tasks from logged
trajectories where a valid test/build command passed, and qualifies tasks for
mixed-signal GRPO (0 < pass_rate < 1).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from rl_harness_proxy.store import ProxyStore

VERIFIER_CMD_RE = re.compile(r"\b(pytest|py\.test|python\s+-m\s+unittest|npm\s+test|cargo\s+test)\b", re.IGNORECASE)


@dataclass(frozen=True)
class SynthesizedRLTask:
    """A verifiable RL task extracted from historical harness logs."""
    trajectory_id: int
    bucket_id: str
    prompt: str
    verifier_cmd: str | None
    reference_response: dict[str, Any]


def synthesize_tasks_from_store(
    store: ProxyStore,
    bucket_id: str,
    *,
    limit: int = 50,
) -> list[SynthesizedRLTask]:
    """Extract verifiable tasks from verified_win=1 non-held-out trajectories."""
    with store.connect() as con:
        rows = con.execute(
            """SELECT id, bucket_id, messages_json, response_json
               FROM trajectories
               WHERE bucket_id = ? AND verified_win = 1 AND tool_valid = 1
                 AND terms_eligible = 1 AND is_held_out = 0
               ORDER BY id DESC LIMIT ?""",
            (bucket_id, limit),
        ).fetchall()

    tasks: list[SynthesizedRLTask] = []
    for r in rows:
        msgs = json.loads(r["messages_json"])
        resp = json.loads(r["response_json"])
        prompt = ""
        for m in reversed(msgs):
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                prompt = m["content"].strip()
                break
        if not prompt:
            continue

        verifier_cmd = None
        for tc in resp.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name") == "bash":
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                cmd = str(args.get("command") or "")
                if VERIFIER_CMD_RE.search(cmd):
                    verifier_cmd = cmd
                    break

        tasks.append(
            SynthesizedRLTask(
                trajectory_id=int(r["id"]),
                bucket_id=r["bucket_id"],
                prompt=prompt,
                verifier_cmd=verifier_cmd,
                reference_response=resp,
            )
        )
    return tasks


def is_mixed_difficulty_group(rewards: list[float]) -> bool:
    """Qualify a task group per HF Harness Adapters (0 < pass_rate < 1 -> non-zero variance)."""
    if not rewards:
        return False
    passes = sum(1 for r in rewards if r > 0.0)
    return 0 < passes < len(rewards)
