"""Fibonacci/phi quantile ladders with Box-Cox / empirical CDF warping and warmup-decay schedules.

Implements the parameter-progression rules from ``phi-warmup-decay``:
- Symmetric ``1 - x`` Fibonacci quantile ladders (18-pt full, 6-pt, 5-pt, 4-pt)
- Box-Cox or empirical CDF warping before sampling, then exact inversion to raw space
- Bracket zooming around a winning sample
- Two-phase warmup -> decay LR multiplier anchored on phi quantiles (0.13 warmup, 0.08 floor)
"""
from __future__ import annotations

import math
from typing import Sequence

PHI_FULL_LADDER: tuple[float, ...] = (
    0.0, 0.01, 0.03, 0.05, 0.08, 0.13, 0.21, 0.34, 0.45,
    0.55, 0.66, 0.79, 0.87, 0.92, 0.95, 0.97, 0.99, 1.0,
)
PHI_6PT: tuple[float, ...] = (0.03, 0.13, 0.34, 0.66, 0.87, 0.97)
PHI_5PT: tuple[float, ...] = (0.08, 0.21, 0.50, 0.79, 0.92)
PHI_4PT: tuple[float, ...] = (0.08, 0.34, 0.66, 0.92)
PHI_FINE_TAIL: tuple[float, ...] = (0.50, 0.55, 0.66, 0.79, 0.87, 0.92, 0.95, 0.97)


def box_cox_forward(x: float, lam: float) -> float:
    """Apply Box-Cox transform to positive ``x``."""
    if x <= 0.0:
        raise ValueError(f"Box-Cox requires x > 0, got {x}")
    if abs(lam) < 1e-12:
        return math.log(x)
    return (x ** lam - 1.0) / lam


def box_cox_inverse(y: float, lam: float) -> float:
    """Invert Box-Cox transform back to positive raw parameter space."""
    if abs(lam) < 1e-12:
        return math.exp(y)
    inner = lam * y + 1.0
    if inner <= 0.0:
        raise ValueError(f"Invalid Box-Cox inverse domain: lam*y + 1 = {inner}")
    return inner ** (1.0 / lam)


def _empirical_quantile(sorted_samples: Sequence[float], q: float) -> float:
    """Invert empirical CDF at quantile ``q`` in [0, 1] by linear interpolation."""
    n = len(sorted_samples)
    if n == 0:
        raise ValueError("empirical_samples must be non-empty")
    if n == 1 or q <= 0.0:
        return float(sorted_samples[0])
    if q >= 1.0:
        return float(sorted_samples[-1])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_samples[lo]) * (1.0 - frac) + float(sorted_samples[hi]) * frac


def phi_quantile_grid(
    low: float,
    high: float,
    *,
    ladder: Sequence[float] = PHI_6PT,
    box_cox_lambda: float | None = None,
    empirical_samples: Sequence[float] | None = None,
) -> list[float]:
    """Generate phi-spaced parameter values over ``[low, high]`` in warped quantile space.

    When ``empirical_samples`` is provided, quantiles are inverted through the empirical CDF
    of samples clipped to ``[low, high]``. Otherwise, if ``box_cox_lambda`` is provided,
    ``[low, high]`` is warped via Box-Cox before sampling ``ladder`` and inverted back.
    """
    if high < low:
        raise ValueError(f"high ({high}) must be >= low ({low})")
    if empirical_samples is not None:
        clipped = sorted(float(v) for v in empirical_samples if low <= v <= high)
        if not clipped:
            raise ValueError("empirical_samples has no values within [low, high]")
        return [_empirical_quantile(clipped, q) for q in ladder]

    if box_cox_lambda is not None:
        y_lo = box_cox_forward(low, box_cox_lambda)
        y_hi = box_cox_forward(high, box_cox_lambda)
        return [box_cox_inverse(y_lo + q * (y_hi - y_lo), box_cox_lambda) for q in ladder]

    return [low + q * (high - low) for q in ladder]


def zoom_bracket(values: Sequence[float], winner_idx: int) -> tuple[float, float]:
    """Return the enclosing bracket ``[a, b]`` around ``winner_idx`` for the next search round."""
    if not values:
        raise ValueError("values must be non-empty")
    if not 0 <= winner_idx < len(values):
        raise IndexError(f"winner_idx {winner_idx} out of range for {len(values)} values")
    lo_idx = max(0, winner_idx - 1)
    hi_idx = min(len(values) - 1, winner_idx + 1)
    return float(values[lo_idx]), float(values[hi_idx])


def phi_lr_multiplier(
    step: int,
    total_steps: int,
    *,
    warmup_frac: float = 0.13,
    min_ratio: float = 0.08,
) -> float:
    """Compute warmup -> cosine-decay LR multiplier anchored on phi quantiles."""
    if total_steps <= 1:
        return 1.0
    s = max(0, min(step, total_steps - 1))
    warmup_steps = max(1, int(round(total_steps * warmup_frac))) if warmup_frac > 0.0 else 0
    if warmup_steps > 0 and s < warmup_steps:
        frac = (s + 1) / warmup_steps
        return min_ratio + (1.0 - min_ratio) * frac
    decay_steps = max(1, total_steps - warmup_steps)
    progress = (s - warmup_steps) / decay_steps
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine
