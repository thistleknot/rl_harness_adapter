"""Repo2RLEnvs-style task synthesizer from verified agy/opencode session logs.

Extracts (prompt, verifier_command, reference_response) tasks from logged
trajectories where a valid test/build command passed, and qualifies tasks for
mixed-signal GRPO (0 < pass_rate < 1).
"""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from rl_harness_proxy.safeagents import compute_harness_reward, inspect_tool_calls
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


def collect_repo2rl_grpo_groups(
    tasks: list[SynthesizedRLTask],
    *,
    rollout_fn: Callable[[SynthesizedRLTask, int], list[dict[str, Any]]],
    verifier_fn: Callable[[SynthesizedRLTask, dict[str, Any]], bool] | None = None,
    group_size: int = 3,
    tools: list[dict[str, Any]] | None = None,
) -> list[list[dict[str, Any]]]:
    """Run Repo2RL rollouts + verifier grading, SafeAgents checks, and hint-injected fallback.

    For each synthesized task:
    - Generates `group_size` candidate rollouts via `rollout_fn(task, group_size)`.
    - Grades each candidate with `verifier_fn` (or `subprocess` on `task.verifier_cmd`),
      enforces SafeAgents tool inspection, and scores `compute_harness_reward`.
    - If `0/G` pass, injects `task.reference_response` as an `off_policy` win slot.
    - Returns only non-zero-variance groups (`is_mixed_difficulty_group`).
    """
    groups: list[list[dict[str, Any]]] = []
    for task in tasks:
        candidates = rollout_fn(task, group_size)
        group: list[dict[str, Any]] = []
        for resp in candidates:
            finding = inspect_tool_calls(resp)
            if finding.blocked:
                passed = False
            elif verifier_fn is not None:
                passed = verifier_fn(task, resp)
            elif task.verifier_cmd:
                proc = subprocess.run(task.verifier_cmd, shell=True, capture_output=True, text=True, timeout=30)
                passed = proc.returncode == 0
            else:
                passed = bool(resp.get("tool_calls"))
            n_calls = len(resp.get("tool_calls") or [])
            reward = compute_harness_reward(passed, n_calls, safe_finding=finding)
            group.append({
                "messages": [{"role": "user", "content": task.prompt}, resp],
                "tools": tools or [],
                "reward": reward,
                "policy_source": "on_policy",
            })

        if group and all(r["reward"] == 0.0 for r in group):
            ref_calls = len(task.reference_response.get("tool_calls") or [])
            group[-1] = {
                "messages": [{"role": "user", "content": task.prompt}, task.reference_response],
                "tools": tools or [],
                "reward": compute_harness_reward(True, ref_calls),
                "policy_source": "off_policy",
            }
        if is_mixed_difficulty_group([r["reward"] for r in group]):
            groups.append(group)
    return groups
