from dataclasses import replace

import numpy as np
import pytest

from openworld.agent import bfs
from openworld.env import WorldConfig
from openworld.experiment import run_world

CFG = WorldConfig()


def test_bfs_distances():
    g = np.zeros((5, 5), dtype=bool)
    g[1:4, 1:4] = True
    g[2, 2] = False  # obstacle in the middle
    d, _ = bfs(g, (1, 1))
    assert d[1, 1] == 0 and d[3, 3] == 4 and d[1, 3] == 2
    assert np.isinf(d[2, 2]) and np.isinf(d[0, 0])


def test_agent_solves_static_worlds():
    cfg = replace(CFG, change_scale=0.0)
    res = run_world(dict(cfg=cfg, seed=1, variant="episodic", episodes=10))
    assert np.mean([r["success"] for r in res["rows"]]) >= 0.9


def test_memory_helps_in_static_world():
    cfg = replace(CFG, change_scale=0.0)
    steps = {}
    for v in ("episodic", "naive"):
        rows = []
        for seed in range(3):
            rows += run_world(dict(cfg=cfg, seed=seed, variant=v, episodes=12))["rows"]
        steps[v] = np.mean([r["steps"] for r in rows if r["episode"] > 0])
    assert steps["naive"] < steps["episodic"]


def test_variants_share_world_history():
    """Episode 0 has no memory, so every persistent variant behaves identically on it."""
    cfg = replace(CFG, change_scale=1.0)
    first = {v: run_world(dict(cfg=cfg, seed=4, variant=v, episodes=1))["rows"][0]["steps"]
             for v in ("episodic", "naive", "oracle")}
    assert first["episodic"] == first["naive"]


def test_learned_prior_separates_room_types():
    pytest.importorskip("torch")
    from openworld.prior import fit_prior
    from openworld.staleness import LAMBDA_GRID

    rng = np.random.default_rng(0)
    n = 200
    typ = rng.integers(2, size=n)
    true = np.where(typ == 0, 2e-4, 1e-2)
    A = np.eye(2)[typ] + 0.2 * rng.normal(size=(n, 2))
    LL = np.zeros((n, len(LAMBDA_GRID)))
    for i in range(n):
        dt = rng.uniform(50, 600, size=6)
        s = rng.random(6) < np.exp(-true[i] * dt)
        x = np.outer(dt, LAMBDA_GRID)
        LL[i] = np.where(s[:, None], -x, np.log(-np.expm1(-x))).sum(0)
    prior, hist = fit_prior(A, LL, steps=600)
    mu, _ = prior.predict(np.eye(2))
    assert hist[-1] < hist[0]
    assert mu[0] < mu[1] and abs(mu[1] - np.log(1e-2)) < 1.0
