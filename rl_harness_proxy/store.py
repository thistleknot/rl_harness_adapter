"""SQLite trajectory, bucket, model-profile, and consolidation store.

Implements the Stage 3 entity model:
BaseModelProfile, HarnessConfig, OracleModelPolicy, AdapterBucket,
Trajectory, EvalSliceItem, ConsolidationRun.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS base_model_profiles (
    model_id      TEXT PRIMARY KEY,
    hf_repo       TEXT NOT NULL,
    gguf_repo     TEXT NOT NULL,
    gguf_file     TEXT NOT NULL,
    quant_format  TEXT NOT NULL,
    context_limit INTEGER NOT NULL,
    supports_mtp  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS harness_configs (
    harness_id          TEXT PRIMARY KEY,
    header_or_path_tag  TEXT NOT NULL UNIQUE,
    outcome_source_type TEXT NOT NULL,
    declared_tools_json TEXT NOT NULL,
    is_optional         INTEGER NOT NULL DEFAULT 0,
    enabled             INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS oracle_model_policies (
    oracle_model_id        TEXT PRIMARY KEY,
    provider_name          TEXT NOT NULL,
    allows_output_training INTEGER NOT NULL DEFAULT 1,
    notes                  TEXT
);

CREATE TABLE IF NOT EXISTS adapter_buckets (
    bucket_id         TEXT PRIMARY KEY,
    bucket_name       TEXT NOT NULL,
    harness_id        TEXT REFERENCES harness_configs(harness_id),
    base_model_id     TEXT NOT NULL REFERENCES base_model_profiles(model_id),
    oracle_model_id   TEXT NOT NULL REFERENCES oracle_model_policies(oracle_model_id),
    status            TEXT NOT NULL DEFAULT 'shadow' CHECK (status IN ('shadow', 'active', 'oracle_only')),
    current_peft_path TEXT,
    current_gguf_path TEXT,
    parity_score      REAL NOT NULL DEFAULT 0.0,
    parity_thresh     REAL NOT NULL DEFAULT 0.90,
    regression_margin REAL NOT NULL DEFAULT 0.02,
    updated_at        DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS trajectories (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id         TEXT NOT NULL,
    harness_id         TEXT NOT NULL REFERENCES harness_configs(harness_id),
    bucket_id          TEXT NOT NULL REFERENCES adapter_buckets(bucket_id),
    provider           TEXT NOT NULL CHECK (provider IN ('openrouter', 'local')),
    model_used         TEXT NOT NULL,
    messages_json      TEXT NOT NULL,
    response_json      TEXT NOT NULL,
    reasoning_chars    INTEGER NOT NULL DEFAULT 0,
    has_valid_reasoning INTEGER NOT NULL DEFAULT 0,
    tool_call_count    INTEGER NOT NULL DEFAULT 0,
    tokens_in          INTEGER NOT NULL DEFAULT 0,
    tokens_out         INTEGER NOT NULL DEFAULT 0,
    cost_usd           REAL NOT NULL DEFAULT 0.0,
    is_streamed        INTEGER NOT NULL DEFAULT 0,
    tool_valid         INTEGER NOT NULL DEFAULT 0,
    terms_eligible     INTEGER NOT NULL DEFAULT 0,
    verified_win       INTEGER CHECK (verified_win IN (0, 1) OR verified_win IS NULL),
    trained_on         INTEGER NOT NULL DEFAULT 0,
    is_held_out        INTEGER NOT NULL DEFAULT 0,
    aha_reviewed       INTEGER NOT NULL DEFAULT 0,
    created_at         DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_traj_train_eligible
    ON trajectories(bucket_id, verified_win, tool_valid, terms_eligible, is_held_out, trained_on);

CREATE INDEX IF NOT EXISTS idx_traj_session
    ON trajectories(session_id, created_at);

CREATE TABLE IF NOT EXISTS eval_slice_items (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    bucket_id            TEXT NOT NULL REFERENCES adapter_buckets(bucket_id),
    trajectory_id        INTEGER NOT NULL UNIQUE REFERENCES trajectories(id),
    oracle_outcome       INTEGER NOT NULL CHECK (oracle_outcome IN (0, 1)),
    declared_schema_hash TEXT NOT NULL,
    pinned_at            DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS consolidation_runs (
    run_id              INTEGER PRIMARY KEY AUTOINCREMENT,
    bucket_id           TEXT NOT NULL REFERENCES adapter_buckets(bucket_id),
    status              TEXT NOT NULL CHECK (status IN ('running', 'promoted', 'kept_shadow', 'discarded_regression', 'failed')),
    new_rows_count      INTEGER NOT NULL DEFAULT 0,
    replay_rows_count   INTEGER NOT NULL DEFAULT 0,
    kl_beta             REAL NOT NULL DEFAULT 0.05,
    candidate_peft_path TEXT,
    candidate_gguf_path TEXT,
    eval_parity_score   REAL,
    error_message       TEXT,
    started_at          DATETIME DEFAULT CURRENT_TIMESTAMP,
    finished_at         DATETIME
);
"""

DEFAULT_OPENCODE_TOOLS = [
    "bash", "shell", "execute", "read", "write", "edit", "glob", "grep",
    "list", "webfetch", "websearch", "todowrite", "todoread", "task", "subagent", "skill",
    "question", "apply_patch", "batch", "lsp",
]


@dataclass(frozen=True)
class BucketRoute:
    """Resolved routing target for a single request."""
    bucket_id: str
    bucket_name: str
    status: str
    base_model_id: str
    hf_repo: str
    gguf_ref: str
    oracle_model_id: str
    allows_output_training: bool
    current_gguf_path: str | None
    oracle_provider: str = "openrouter"


class ProxyStore:
    """Thread-safe SQLite store for trajectories, buckets, and consolidation runs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as con:
            con.executescript(SCHEMA_SQL)
            cols = {r[1] for r in con.execute("PRAGMA table_info(trajectories)").fetchall()}
            if "aha_reviewed" not in cols:
                con.execute("ALTER TABLE trajectories ADD COLUMN aha_reviewed INTEGER NOT NULL DEFAULT 0")
        self.seed_defaults()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.db_path, timeout=30.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def seed_defaults(self) -> None:
        """Seed the two 4B Qwen3.5 GGUF profiles, four harnesses, oracle policy, and default buckets."""
        with self.connect() as con:
            con.executemany(
                """INSERT OR IGNORE INTO base_model_profiles
                   (model_id, hf_repo, gguf_repo, gguf_file, quant_format, context_limit, supports_mtp)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        "qwopus35-4b-v3-mtp",
                        "Jackrong/Qwopus3.5-4B-v3-MTP",
                        "hf.co/Jackrong/Qwopus3.5-4B-v3-MTP-GGUF",
                        "Qwopus3.5-4B-v3-MTP-Q4_K_M.gguf",
                        "Q4_K_M",
                        32768,
                        1,
                    ),
                    (
                        "kestrel-4b-coder",
                        "Jackrong/Kestrel-4B-Coder",
                        "hf.co/Jackrong/Kestrel-4B-Coder-GGUF",
                        "Kestrel-4B-Coder-Q4_K_M.gguf",
                        "Q4_K_M",
                        32768,
                        1,
                    ),
                    (
                        "qwen4-9b",
                        "AGofficial/Qwen4-9b-Preview",
                        "hf.co/AGofficial/Qwen4-9b-Preview",
                        "Qwen4-9B-Preview.gguf",
                        "Q4_K_M",
                        131072,
                        0,
                    ),
                ],
            )
            con.executemany(
                """INSERT OR IGNORE INTO harness_configs
                   (harness_id, header_or_path_tag, outcome_source_type, declared_tools_json, is_optional, enabled)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                [
                    ("opencode", "opencode", "opencode_plugin_hook", json.dumps(DEFAULT_OPENCODE_TOOLS), 0, 1),
                    ("harness", "harness", "verify_gate_hook", json.dumps([]), 0, 1),
                    ("pi", "pi", "pi_extension_hook", json.dumps([]), 0, 1),
                    ("hermes", "hermes", "hermes_telemetry_hook", json.dumps([]), 1, 1),
                ],
            )
            con.executemany(
                """INSERT OR IGNORE INTO oracle_model_policies
                   (oracle_model_id, provider_name, allows_output_training, notes)
                   VALUES (?, ?, ?, ?)""",
                [
                    ("qwen/qwen3.8-flash", "openrouter", 1, "Default open-weight oracle for distillation"),
                    ("z-ai/glm-5.3-flash", "openrouter", 1, "Secondary oracle configured in opencode"),
                    ("deepseek/deepseek-v4.1-flash-1017", "openrouter", 1, "DeepSeek oracle"),
                    ("anthropic/claude-sonnet-4", "openrouter", 0, "Restricted terms: oracle-only, no output training"),
                    ("qwen/qwen4-35b-a3b", "nvidia", 1, "NVIDIA NIM Qwen4-35B-A3B open-weight oracle"),
                ],
            )
            default_buckets = [
                ("opencode:tool_orch", "tool_orch", "opencode", "qwopus35-4b-v3-mtp", "qwen/qwen3.8-flash", "shadow"),
                ("opencode:coder", "coder", "opencode", "kestrel-4b-coder", "qwen/qwen3.8-flash", "shadow"),
                ("opencode:qwen4_research", "qwen4_research", "opencode", "qwen4-9b", "qwen/qwen4-35b-a3b", "shadow"),
                ("opencode:oracle_debug", "oracle_debug", "opencode", "qwopus35-4b-v3-mtp", "qwen/qwen3.8-flash", "oracle_only"),
                ("harness:tool_orch", "tool_orch", "harness", "qwopus35-4b-v3-mtp", "qwen/qwen3.8-flash", "shadow"),
                ("pi:tool_orch", "tool_orch", "pi", "qwopus35-4b-v3-mtp", "qwen/qwen3.8-flash", "shadow"),
                ("pi:coder", "coder", "pi", "kestrel-4b-coder", "qwen/qwen3.8-flash", "shadow"),
                ("pi:oracle_debug", "oracle_debug", "pi", "qwopus35-4b-v3-mtp", "qwen/qwen3.8-flash", "oracle_only"),
                ("hermes:tool_orch", "tool_orch", "hermes", "qwopus35-4b-v3-mtp", "qwen/qwen3.8-flash", "shadow"),
                ("hermes:coder", "coder", "hermes", "kestrel-4b-coder", "qwen/qwen3.8-flash", "shadow"),
                ("hermes:oracle_debug", "oracle_debug", "hermes", "qwopus35-4b-v3-mtp", "qwen/qwen3.8-flash", "oracle_only"),
            ]
            con.executemany(
                """INSERT OR IGNORE INTO adapter_buckets
                   (bucket_id, bucket_name, harness_id, base_model_id, oracle_model_id, status)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                default_buckets,
            )

    def get_harness(self, harness_id: str) -> dict[str, Any] | None:
        with self.connect() as con:
            row = con.execute(
                "SELECT * FROM harness_configs WHERE harness_id = ? AND enabled = 1",
                (harness_id,),
            ).fetchone()
        return dict(row) if row else None

    def get_bucket_route(self, bucket_id: str) -> BucketRoute | None:
        with self.connect() as con:
            row = con.execute(
                """SELECT b.bucket_id, b.bucket_name, b.status, b.base_model_id,
                          m.hf_repo, m.gguf_repo, m.gguf_file,
                          b.oracle_model_id, o.allows_output_training, b.current_gguf_path,
                          o.provider_name
                   FROM adapter_buckets b
                   JOIN base_model_profiles m ON b.base_model_id = m.model_id
                   JOIN oracle_model_policies o ON b.oracle_model_id = o.oracle_model_id
                   WHERE b.bucket_id = ?""",
                (bucket_id,),
            ).fetchone()
        if not row:
            return None
        return BucketRoute(
            bucket_id=row["bucket_id"],
            bucket_name=row["bucket_name"],
            status=row["status"],
            base_model_id=row["base_model_id"],
            hf_repo=row["hf_repo"],
            gguf_ref=f"{row['gguf_repo']}:{row['gguf_file']}",
            oracle_model_id=row["oracle_model_id"],
            allows_output_training=bool(row["allows_output_training"]),
            current_gguf_path=row["current_gguf_path"],
            oracle_provider=row["provider_name"],
        )

    def set_bucket_status(self, bucket_id: str, status: str, gguf_path: str | None = None) -> None:
        with self.connect() as con:
            con.execute(
                """UPDATE adapter_buckets
                   SET status = ?, current_gguf_path = COALESCE(?, current_gguf_path),
                       updated_at = CURRENT_TIMESTAMP
                   WHERE bucket_id = ?""",
                (status, gguf_path, bucket_id),
            )

    def insert_trajectory(
        self,
        *,
        session_id: str,
        harness_id: str,
        bucket_id: str,
        provider: str,
        model_used: str,
        messages_json: str,
        response_json: str,
        reasoning_chars: int,
        has_valid_reasoning: bool,
        tool_call_count: int,
        tokens_in: int,
        tokens_out: int,
        cost_usd: float,
        is_streamed: bool,
        tool_valid: bool,
        terms_eligible: bool,
        is_held_out: bool = False,
        verified_win: int | None = None,
    ) -> int:
        with self.connect() as con:
            cur = con.execute(
                """INSERT INTO trajectories (
                       session_id, harness_id, bucket_id, provider, model_used,
                       messages_json, response_json, reasoning_chars, has_valid_reasoning,
                       tool_call_count, tokens_in, tokens_out, cost_usd, is_streamed,
                       tool_valid, terms_eligible, verified_win, is_held_out
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    session_id, harness_id, bucket_id, provider, model_used,
                    messages_json, response_json, reasoning_chars, int(has_valid_reasoning),
                    tool_call_count, tokens_in, tokens_out, cost_usd, int(is_streamed),
                    int(tool_valid), int(terms_eligible), verified_win, int(is_held_out),
                ),
            )
            return int(cur.lastrowid)

    def record_outcome(
        self,
        *,
        verified_win: int | None,
        trajectory_id: int | None = None,
        session_id: str | None = None,
        harness_id: str | None = None,
    ) -> int:
        """Update verified_win on a specific trajectory or the latest trajectory in a session."""
        with self.connect() as con:
            if trajectory_id is not None:
                h_clause = " AND harness_id = ?" if harness_id else ""
                params: tuple[Any, ...] = (verified_win, trajectory_id, harness_id) if harness_id else (verified_win, trajectory_id)
                cur = con.execute(
                    f"UPDATE trajectories SET verified_win = ? WHERE id = ?{h_clause}",
                    params,
                )
                return cur.rowcount
            if session_id is not None:
                h_clause = " AND harness_id = ?" if harness_id else ""
                params_tail: tuple[Any, ...] = (session_id, harness_id) if harness_id else (session_id,)
                latest = con.execute(
                    f"SELECT id FROM trajectories WHERE session_id = ?{h_clause} ORDER BY id DESC LIMIT 1",
                    params_tail,
                ).fetchone()
                if latest is None:
                    return 0
                latest_id = int(latest[0])
                cur = con.execute(
                    "UPDATE trajectories SET verified_win = ? WHERE id = ?",
                    (verified_win, latest_id),
                )
                updated = cur.rowcount
                if verified_win == 1:
                    prev_labeled = con.execute(
                        f"SELECT MAX(id) FROM trajectories WHERE session_id = ?{h_clause} AND id < ? AND verified_win IS NOT NULL",
                        (*params_tail, latest_id),
                    ).fetchone()
                    floor_id = int(prev_labeled[0]) if prev_labeled and prev_labeled[0] is not None else 0
                    cur2 = con.execute(
                        f"""UPDATE trajectories SET verified_win = 1
                           WHERE session_id = ?{h_clause} AND id > ? AND id < ?
                             AND verified_win IS NULL AND tool_valid = 1""",
                        (*params_tail, floor_id, latest_id),
                    )
                    updated += cur2.rowcount
                return updated
        return 0

    def list_unreviewed_aha_trajectories(self, *, limit: int = 500) -> list[dict[str, Any]]:
        """Return trajectories not yet scanned for 'aha' prompt spans (aha_reviewed = 0)."""
        with self.connect() as con:
            rows = con.execute(
                """SELECT id, session_id, harness_id, bucket_id, messages_json
                   FROM trajectories
                   WHERE aha_reviewed = 0
                   ORDER BY id ASC LIMIT ?""",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def mark_aha_reviewed(self, trajectory_ids: list[int]) -> int:
        """Tag trajectories as reviewed for 'aha' spans so rollouts are never scanned twice."""
        if not trajectory_ids:
            return 0
        with self.connect() as con:
            con.executemany(
                "UPDATE trajectories SET aha_reviewed = 1 WHERE id = ?",
                [(int(tid),) for tid in trajectory_ids],
            )
        return len(trajectory_ids)
