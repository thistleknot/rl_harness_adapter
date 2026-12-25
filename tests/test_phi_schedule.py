"""Tests for Box-Cox / empirical-CDF phi-quantile ladders and warmup-decay LR schedules."""
from __future__ import annotations

import math

import pytest

from rl_harness_proxy.phi_schedule import (
    PHI_4PT,
    PHI_5PT,
    PHI_6PT,
    PHI_FULL_LADDER,
    box_cox_forward,
    box_cox_inverse,
    phi_lr_multiplier,
    phi_quantile_grid,
    zoom_bracket,
)
from rl_harness_proxy.unsloth_worker import parse_args as parse_unsloth_args


def test_phi_ladders_are_symmetric() -> None:
    for ladder in (PHI_FULL_LADDER, PHI_6PT, PHI_5PT, PHI_4PT):
        for a, b in zip(ladder, reversed(ladder)):
            assert math.isclose(a + b, 1.0, abs_tol=1e-9)


def test_box_cox_roundtrip_and_log_lr_grid() -> None:
    for lam in (0.0, 0.25, 0.5, 1.0):
        for x in (1e-5, 0.05, 0.5, 3.0):
            assert math.isclose(box_cox_inverse(box_cox_forward(x, lam), lam), x, rel_tol=1e-9)

    grid = phi_quantile_grid(1e-5, 1e-3, ladder=PHI_4PT, box_cox_lambda=0.0)
    assert len(grid) == 4
    assert all(1e-5 < v < 1e-3 for v in grid)
    # Log-warped midpoint (0.34, 0.66) is geometric, not arithmetic.
    assert grid[1] < 1e-4 < grid[2]


def test_empirical_cdf_warp_and_zoom_bracket() -> None:
    samples = [0.01, 0.02, 0.05, 0.10, 0.50, 0.90]
    grid = phi_quantile_grid(0.0, 1.0, ladder=PHI_5PT, empirical_samples=samples)
    assert len(grid) == 5
    assert grid == sorted(grid)
    assert zoom_bracket(grid, 2) == (grid[1], grid[3])
    assert zoom_bracket(grid, 0) == (grid[0], grid[1])
    with pytest.raises(IndexError):
        zoom_bracket(grid, 99)


def test_phi_lr_multiplier_warmup_peak_decay() -> None:
    vals = [phi_lr_multiplier(s, 20) for s in range(20)]
    assert vals[0] > 0.08
    assert vals[2] == pytest.approx(1.0)
    assert vals[-1] < vals[3]
    assert vals[-1] >= 0.08


def test_unsloth_worker_defaults_use_phi_warmup_and_cosine_decay() -> None:
    args = parse_unsloth_args(
        ["--model-name", "m", "--train-jsonl", "t.jsonl", "--output-dir", "out"]
    )
    assert args.warmup_ratio == pytest.approx(0.13)
    assert args.lr_scheduler_type == "cosine"
