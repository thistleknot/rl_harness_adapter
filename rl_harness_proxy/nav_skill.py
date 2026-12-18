"""Persistent NavSkill (Psi_t) experience base for NavRSI (arXiv:2612.25663)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class HookRecord:
    """Single evaluated hook modification record distilled into NavSkill."""
    round_idx: int
    role: str
    target_objectives: list[str]
    hook_name: str  # h_sys | h_ctx | h_pre | h_post | h_fin
    summary: str
    deltas: dict[str, float]
    accepted: bool
    autofa_category: str | None = None


@dataclass
class NavSkill:
    """Evolving natural-language + structured skill base Psi_t."""
    bottlenecks: dict[str, str] = field(default_factory=dict)
    retained: list[HookRecord] = field(default_factory=list)
    abandoned: list[HookRecord] = field(default_factory=list)
    hypotheses: list[str] = field(default_factory=list)

    def update(
        self,
        records: list[HookRecord],
        *,
        autofa_diagnoses: list[dict[str, Any]] | None = None,
    ) -> None:
        """Distill accepted and rejected hook variants + optional AutoFA diagnoses."""
        for rec in records:
            if rec.accepted:
                self.retained.append(rec)
            else:
                self.abandoned.append(rec)
            for obj in rec.target_objectives:
                delta = rec.deltas.get(obj, 0.0)
                status = "helped" if (rec.accepted and delta > 0) else "hurt/neutral"
                self.bottlenecks[obj] = f"Last edit ({rec.hook_name}: {rec.summary}) {status} ({delta:+.3f})."

        if autofa_diagnoses:
            for diag in autofa_diagnoses:
                cat = str(diag.get("category") or diag.get("failure_mode") or "").strip()
                hint = str(diag.get("summary") or diag.get("recommendation") or "").strip()
                if cat:
                    entry = f"[AutoFA:{cat}] {hint}".strip()
                    if entry not in self.hypotheses:
                        self.hypotheses.append(entry)

    def render_guidance(self, target_objectives: tuple[str, ...]) -> str:
        """Render concise targeted hook guidance for Propose(g_{t,s}, Psi_t)."""
        lines = [f"Target objectives: {', '.join(target_objectives)}"]
        for obj in target_objectives:
            if obj in self.bottlenecks:
                lines.append(f"- Bottleneck ({obj}): {self.bottlenecks[obj]}")
        if self.retained:
            recent_ok = self.retained[-3:]
            lines.append("Retained hook patterns: " + "; ".join(f"{r.hook_name}:{r.summary}" for r in recent_ok))
        if self.abandoned:
            recent_bad = self.abandoned[-3:]
            lines.append("Avoid failed patterns: " + "; ".join(f"{r.hook_name}:{r.summary}" for r in recent_bad))
        if self.hypotheses:
            lines.append("Open hypotheses: " + "; ".join(self.hypotheses[-3:]))
        return "\n".join(lines)

    def save(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "bottlenecks": self.bottlenecks,
            "retained": [asdict(r) for r in self.retained],
            "abandoned": [asdict(r) for r in self.abandoned],
            "hypotheses": self.hypotheses,
        }
        dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return dest

    @classmethod
    def load(cls, path: str | Path) -> NavSkill:
        src = Path(path)
        if not src.is_file():
            return cls()
        data = json.loads(src.read_text(encoding="utf-8"))
        return cls(
            bottlenecks=dict(data.get("bottlenecks") or {}),
            retained=[HookRecord(**r) for r in (data.get("retained") or [])],
            abandoned=[HookRecord(**r) for r in (data.get("abandoned") or [])],
            hypotheses=list(data.get("hypotheses") or []),
        )
