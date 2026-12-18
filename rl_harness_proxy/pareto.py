"""Multi-objective Pareto frontier navigation for NavRSI (arXiv:2612.25663)."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Iterable

OBJECTIVE_NAMES: tuple[str, ...] = ("win_rate", "safety_rate", "neg_tokens", "neg_tool_calls")


@dataclass(frozen=True)
class HarnessCandidate:
    """Evaluated harness variant with its raw 4D objective vector."""
    variant_id: str
    objectives: dict[str, float]
    parent_id: str | None = None
    hooks: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class NormalizationStats:
    """Fixed min-max normalization z(.) anchored on initial harnesses."""
    mins: dict[str, float]
    maxs: dict[str, float]
    keys: tuple[str, ...] = OBJECTIVE_NAMES

    def normalize(self, obj: dict[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        for k in self.keys:
            lo = self.mins[k]
            hi = self.maxs[k]
            span = hi - lo
            if span <= 1e-12:
                out[k] = 1.0 if obj.get(k, lo) >= lo else 0.0
            else:
                val = (obj.get(k, lo) - lo) / span
                out[k] = max(0.0, val)
        return out


@dataclass(frozen=True)
class DirectionSpec:
    """Selected optimization direction g_{t,s} from SelectDirections."""
    parent_id: str
    target_objectives: tuple[str, ...]
    tolerances: dict[str, float]
    role: str  # "exploit" | "explore"


def fit_normalization(
    candidates: Iterable[HarnessCandidate],
    keys: tuple[str, ...] = OBJECTIVE_NAMES,
) -> NormalizationStats:
    """Anchor fixed normalization z(.) on initial harnesses."""
    items = list(candidates)
    if not items:
        raise ValueError("Cannot fit normalization on empty candidate list")
    mins = {k: min(c.objectives.get(k, 0.0) for c in items) for k in keys}
    maxs = {k: max(c.objectives.get(k, 0.0) for c in items) for k in keys}
    return NormalizationStats(mins=mins, maxs=maxs, keys=keys)


def dominates(a: dict[str, float], b: dict[str, float], keys: tuple[str, ...] = OBJECTIVE_NAMES) -> bool:
    """Return True if normalized vector a Pareto-dominates b (higher is better)."""
    return all(a[k] >= b[k] for k in keys) and any(a[k] > b[k] for k in keys)


def pareto_frontier(
    archive: Iterable[HarnessCandidate],
    norm: NormalizationStats,
) -> list[HarnessCandidate]:
    """Return the non-dominated Pareto frontier F_t from archive A_t."""
    items = list(archive)
    normed = [(c, norm.normalize(c.objectives)) for c in items]
    frontier: list[HarnessCandidate] = []
    for cand, vec in normed:
        if not any(dominates(other_vec, vec, norm.keys) for other_c, other_vec in normed if other_c.variant_id != cand.variant_id):
            frontier.append(cand)
    return frontier


def compute_hypervolume(
    frontier: Iterable[HarnessCandidate],
    norm: NormalizationStats,
    *,
    samples: int = 2048,
    seed: int = 0,
) -> float:
    """Estimate normalized hypervolume HV(F; 0) in [0, 1]^d via deterministic MC."""
    pts = [norm.normalize(c.objectives) for c in frontier]
    if not pts:
        return 0.0
    rng = random.Random(seed)
    keys = norm.keys
    dominated = 0
    for _ in range(samples):
        probe = [rng.random() for _ in keys]
        if any(all(p[k] >= probe[idx] for idx, k in enumerate(keys)) for p in pts):
            dominated += 1
    return dominated / float(samples)


def exclusive_hypervolume(
    candidate: HarnessCandidate,
    frontier: list[HarnessCandidate],
    norm: NormalizationStats,
    *,
    samples: int = 2048,
    seed: int = 0,
) -> float:
    """Exclusive hypervolume contribution ΔHV(H, F_t) = HV(F_t) - HV(F_t \\ {H})."""
    full = compute_hypervolume(frontier, norm, samples=samples, seed=seed)
    without = [c for c in frontier if c.variant_id != candidate.variant_id]
    return max(0.0, full - compute_hypervolume(without, norm, samples=samples, seed=seed))


def select_directions(
    frontier: list[HarnessCandidate],
    norm: NormalizationStats,
    *,
    slots: int = 2,
    tolerances: dict[str, float] | None = None,
) -> list[DirectionSpec]:
    """Select S exploit/explore optimization directions from the Pareto frontier."""
    if not frontier:
        raise ValueError("Cannot select directions from an empty Pareto frontier")
    tol = tolerances or {k: 0.05 for k in norm.keys}
    normed = {c.variant_id: norm.normalize(c.objectives) for c in frontier}
    directions: list[DirectionSpec] = []

    for s in range(slots):
        if s % 2 == 0 or len(frontier) == 1:
            parent = max(frontier, key=lambda c: exclusive_hypervolume(c, frontier, norm))
            pvec = normed[parent.variant_id]
            weakest = tuple(sorted(norm.keys, key=lambda k: pvec[k])[:2])
            directions.append(DirectionSpec(parent.variant_id, weakest, tol, "exploit"))
        else:
            def _sparsity(c: HarnessCandidate) -> float:
                v = normed[c.variant_id]
                dists = [
                    sum((v[k] - normed[o.variant_id][k]) ** 2 for k in norm.keys) ** 0.5
                    for o in frontier if o.variant_id != c.variant_id
                ]
                return min(dists) if dists else 0.0

            parent = max(frontier, key=_sparsity)
            pvec = normed[parent.variant_id]
            weakest = tuple(sorted(norm.keys, key=lambda k: pvec[k])[:2])
            directions.append(DirectionSpec(parent.variant_id, weakest, tol, "explore"))
    return directions


def compute_improvement(
    candidate_obj: dict[str, float],
    parent_obj: dict[str, float],
    target_objectives: tuple[str, ...],
    norm: NormalizationStats,
    *,
    tolerances: dict[str, float] | None = None,
) -> tuple[bool, float]:
    """Compute NavRSI I(H') and enforce non-target regression tolerances ε_j."""
    tol = tolerances or {k: 0.05 for k in norm.keys}
    cvec = norm.normalize(candidate_obj)
    pvec = norm.normalize(parent_obj)

    for k in norm.keys:
        if k not in target_objectives and cvec[k] < pvec[k] - tol.get(k, 0.05):
            return False, -1.0

    if not target_objectives:
        return True, 0.0
    deltas = [cvec[k] - pvec[k] for k in target_objectives]
    return True, sum(deltas) / len(deltas)
