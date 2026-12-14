"""AIP-style enforced procedure & audit log + NOOA pass-by-reference TrajectoryView.

Provides:
- `PipelineProcedure`: declarative step runner enforcing `required_prior` dependencies,
  `mode="deterministic" | "llm"` tagging, and JSON-serializable `export_audit()`.
- `TrajectoryView`: pass-by-reference inspector (`preview_trajectories()`,
  `read_trajectory_span()`) that deterministically enforces `SafeAgents`
  `restricted_paths` before returning any trajectory content.
- `build_consolidation_procedure()`: wires the enforced 8-gate pipeline sequence
  `import -> filter -> safeagents -> repo2rl -> train -> export -> parity_eval -> promote`.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Literal, Sequence

from rl_harness_proxy.safeagents import SafeAgentsFinding, inspect_tool_calls
from rl_harness_proxy.store import ProxyStore

StepMode = Literal["deterministic", "llm"]
StepStatus = Literal["passed", "failed"]

PIPELINE_GATE_ORDER: tuple[str, ...] = (
    "import",
    "filter",
    "safeagents",
    "repo2rl",
    "train",
    "export",
    "parity_eval",
    "promote",
)


@dataclass(frozen=True)
class ProcedureStep:
    """One declarative step in an enforced pipeline procedure.

    Require: `name` is unique within a procedure; `fn` accepts a shared `state` dict.
    Guarantee: `required_prior` names steps that must have status `passed` first.
    """

    name: str
    mode: StepMode
    fn: Callable[[dict[str, Any]], Any]
    required_prior: tuple[str, ...] = ()
    mandatory: bool = True


@dataclass(frozen=True)
class StepAuditRecord:
    """Immutable audit entry recorded for every executed procedure step."""

    step_name: str
    mode: StepMode
    status: StepStatus
    duration_s: float
    summary: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict representation."""
        return asdict(self)


class ProcedureError(RuntimeError):
    """Raised when a mandatory AIP step fails, preconditions fail, or SafeAgents blocks access."""


class PipelineProcedure:
    """Enforced, auditable step runner for RL harness consolidation pipelines.

    Require: steps are registered with unique names in valid topological order.
    Guarantee: no step runs unless all `required_prior` steps passed; every
               execution appends a `StepAuditRecord` to `self.audit_log`.
    Maintain: `state` holds intermediate pipeline artifacts without silent
              continuation when a mandatory step fails.
    Assert: a failed mandatory step or missing prior raises `ProcedureError` immediately.
    """

    def __init__(self, steps: Sequence[ProcedureStep]) -> None:
        seen: set[str] = set()
        for step in steps:
            if step.name in seen:
                raise ValueError(f"Duplicate procedure step: {step.name}")
            seen.add(step.name)
        self.steps = list(steps)
        self.audit_log: list[StepAuditRecord] = []

    def run(self, initial_state: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute all steps in order, enforcing preconditions and recording audits."""
        state: dict[str, Any] = dict(initial_state or {})
        passed: set[str] = set()
        self.audit_log = []

        for step in self.steps:
            missing = [req for req in step.required_prior if req not in passed]
            if missing:
                msg = f"Step '{step.name}' blocked; missing prior steps: {missing}"
                self.audit_log.append(
                    StepAuditRecord(
                        step_name=step.name,
                        mode=step.mode,
                        status="failed",
                        duration_s=0.0,
                        error=msg,
                    )
                )
                raise ProcedureError(msg)

            t0 = time.monotonic()
            try:
                out = step.fn(state)
                dt = round(time.monotonic() - t0, 4)
                summary = f"type={type(out).__name__}"
                if isinstance(out, dict) and "summary" in out:
                    summary = str(out["summary"])
                self.audit_log.append(
                    StepAuditRecord(
                        step_name=step.name,
                        mode=step.mode,
                        status="passed",
                        duration_s=dt,
                        summary=summary,
                    )
                )
                passed.add(step.name)
            except Exception as ex:
                dt = round(time.monotonic() - t0, 4)
                err = f"{type(ex).__name__}: {ex}"
                self.audit_log.append(
                    StepAuditRecord(
                        step_name=step.name,
                        mode=step.mode,
                        status="failed",
                        duration_s=dt,
                        error=err,
                    )
                )
                if step.mandatory:
                    raise ProcedureError(f"Mandatory step '{step.name}' failed: {err}") from ex

        return state

    def export_audit(self) -> list[dict[str, Any]]:
        """Return the full step audit trail as JSON-serializable dicts."""
        return [rec.to_dict() for rec in self.audit_log]


class TrajectoryView:
    """NOOA-style pass-by-reference view over `ProxyStore` trajectories.

    Callers inspect lightweight metadata via `preview_trajectories()` and fetch
    bounded character slices via `read_trajectory_span()`. Every span read
    deterministically enforces `SafeAgents` `restricted_paths` before returning content.
    """

    def __init__(
        self,
        store: ProxyStore,
        *,
        restricted_paths: tuple[str, ...] = (),
    ) -> None:
        self.store = store
        self.restricted_paths = tuple(p for p in restricted_paths if p)

    def preview_trajectories(
        self,
        bucket_id: str | None = None,
        *,
        limit: int = 20,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Return lightweight trajectory metadata without loading full message payloads."""
        limit = max(1, int(limit))
        offset = max(0, int(offset))
        where = "WHERE bucket_id = ?" if bucket_id is not None else ""
        params: tuple[Any, ...] = (bucket_id, limit, offset) if bucket_id is not None else (limit, offset)
        sql = f"""
            SELECT id, session_id, harness_id, bucket_id, provider, model_used,
                   reasoning_chars, has_valid_reasoning, tool_call_count,
                   tool_valid, terms_eligible, verified_win, trained_on, is_held_out,
                   LENGTH(messages_json) AS messages_chars,
                   LENGTH(response_json) AS response_chars,
                   created_at
            FROM trajectories
            {where}
            ORDER BY id DESC
            LIMIT ? OFFSET ?
        """
        with self.store.connect() as con:
            return [dict(r) for r in con.execute(sql, params).fetchall()]

    def _check_safeagents(self, trajectory_id: int, raw_text: str, field: str) -> None:
        """Deterministically block restricted paths or SafeAgents-flagged tool calls."""
        if any(rp in raw_text for rp in self.restricted_paths):
            raise ProcedureError(
                f"SafeAgents blocked {field} read for trajectory {trajectory_id}: restricted_paths match"
            )
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            parsed = None

        messages_to_check: list[dict[str, Any]] = []
        if isinstance(parsed, dict):
            messages_to_check.append(parsed)
        elif isinstance(parsed, list):
            messages_to_check.extend(m for m in parsed if isinstance(m, dict))

        for msg in messages_to_check:
            finding: SafeAgentsFinding = inspect_tool_calls(
                msg, restricted_paths=self.restricted_paths
            )
            if finding.blocked:
                raise ProcedureError(
                    f"SafeAgents blocked {field} read for trajectory {trajectory_id}: flags={finding.flags}"
                )

    def read_trajectory_span(
        self,
        trajectory_id: int,
        *,
        field: Literal["messages", "response"] = "messages",
        offset: int = 0,
        limit: int = 2000,
    ) -> dict[str, Any]:
        """Read a bounded slice of `messages_json` or `response_json` after SafeAgents checks."""
        if field not in ("messages", "response"):
            raise ValueError(f"Unsupported trajectory field: {field!r}")
        col = "messages_json" if field == "messages" else "response_json"
        with self.store.connect() as con:
            row = con.execute(
                f"SELECT id, {col} AS payload FROM trajectories WHERE id = ?",
                (trajectory_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Trajectory {trajectory_id} not found")

        raw_text = str(row["payload"] or "")
        self._check_safeagents(trajectory_id, raw_text, field)

        start = max(0, int(offset))
        span_len = max(1, int(limit))
        end = start + span_len
        return {
            "trajectory_id": trajectory_id,
            "field": field,
            "offset": start,
            "limit": span_len,
            "total_chars": len(raw_text),
            "has_more": end < len(raw_text),
            "content": raw_text[start:end],
        }


def build_consolidation_procedure(
    *,
    import_fn: Callable[[dict[str, Any]], Any] | None = None,
    filter_fn: Callable[[dict[str, Any]], Any] | None = None,
    safeagents_fn: Callable[[dict[str, Any]], Any] | None = None,
    repo2rl_fn: Callable[[dict[str, Any]], Any] | None = None,
    train_fn: Callable[[dict[str, Any]], Any] | None = None,
    export_fn: Callable[[dict[str, Any]], Any] | None = None,
    parity_eval_fn: Callable[[dict[str, Any]], Any] | None = None,
    promote_fn: Callable[[dict[str, Any]], Any] | None = None,
    restricted_paths: tuple[str, ...] = (),
) -> PipelineProcedure:
    """Construct the enforced 8-gate RL consolidation procedure.

    Gate sequence:
      import -> filter -> safeagents -> repo2rl -> train -> export -> parity_eval -> promote
    """

    def _default_import(state: dict[str, Any]) -> dict[str, Any]:
        rows = list(state.get("trajectories") or [])
        state["imported_rows"] = rows
        return {"summary": f"imported={len(rows)}"}

    def _default_filter(state: dict[str, Any]) -> dict[str, Any]:
        rows = list(state.get("imported_rows") or [])
        kept = [
            r for r in rows
            if r.get("tool_valid", True) and r.get("terms_eligible", True) and not r.get("is_held_out", False)
        ]
        state["filtered_rows"] = kept
        return {"summary": f"filtered={len(kept)}/{len(rows)}"}

    def _default_safeagents(state: dict[str, Any]) -> dict[str, Any]:
        rows = list(state.get("filtered_rows") or [])
        clean: list[dict[str, Any]] = []
        blocked_count = 0
        for r in rows:
            resp = r.get("response") if isinstance(r.get("response"), dict) else {}
            if not resp and isinstance(r.get("response_json"), str):
                try:
                    resp = json.loads(r["response_json"])
                except json.JSONDecodeError:
                    resp = {}
            finding = inspect_tool_calls(resp, restricted_paths=restricted_paths)
            if finding.blocked:
                blocked_count += 1
            else:
                clean.append(r)
        state["safe_rows"] = clean
        state["safeagents_blocked"] = blocked_count
        return {"summary": f"clean={len(clean)}, blocked={blocked_count}"}

    def _default_repo2rl(state: dict[str, Any]) -> dict[str, Any]:
        rows = list(state.get("safe_rows") or [])
        state["rl_tasks"] = rows
        return {"summary": f"tasks={len(rows)}"}

    def _default_train(state: dict[str, Any]) -> dict[str, Any]:
        state.setdefault("peft_path", "cand_peft")
        return {"summary": f"peft={state['peft_path']}"}

    def _default_export(state: dict[str, Any]) -> dict[str, Any]:
        state.setdefault("gguf_path", "adapter.gguf")
        return {"summary": f"gguf={state['gguf_path']}"}

    def _default_parity_eval(state: dict[str, Any]) -> dict[str, Any]:
        score = state.get("parity_score", 1.0)
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"Invalid parity score: {score!r}")
        state["parity_score"] = float(score)
        return {"summary": f"parity={state['parity_score']:.4f}"}

    def _default_promote(state: dict[str, Any]) -> dict[str, Any]:
        thresh = float(state.get("parity_thresh", 0.90))
        score = float(state["parity_score"])
        promoted = score >= thresh
        state["promoted"] = promoted
        return {"summary": f"promoted={promoted}"}

    steps = [
        ProcedureStep("import", "deterministic", import_fn or _default_import, ()),
        ProcedureStep("filter", "deterministic", filter_fn or _default_filter, ("import",)),
        ProcedureStep("safeagents", "deterministic", safeagents_fn or _default_safeagents, ("filter",)),
        ProcedureStep("repo2rl", "deterministic", repo2rl_fn or _default_repo2rl, ("safeagents",)),
        ProcedureStep("train", "llm", train_fn or _default_train, ("repo2rl",)),
        ProcedureStep("export", "deterministic", export_fn or _default_export, ("train",)),
        ProcedureStep("parity_eval", "deterministic", parity_eval_fn or _default_parity_eval, ("export",)),
        ProcedureStep("promote", "deterministic", promote_fn or _default_promote, ("parity_eval",)),
    ]
    return PipelineProcedure(steps)
