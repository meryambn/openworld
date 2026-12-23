from dataclasses import replace

import numpy as np

from openworld.agent import bfs
from openworld.env import DOOR, FREE, WALL, World, WorldConfig, _bresenham

CFG = WorldConfig()


def test_layout_border_and_size():
    w = World(CFG, 0)
    assert w.grid.shape == (CFG.size, CFG.size)
    assert (w.grid[0] == WALL).all() and (w.grid[-1] == WALL).all()
    assert (w.grid[:, 0] == WALL).all() and (w.grid[:, -1] == WALL).all()


def test_rooms_connected_without_doors():
    """Permanent passages form a spanning tree, so every room is reachable even if all doors close."""
    for seed in range(5):
        w = World(CFG, seed)
        dist, _ = bfs(w.grid == FREE, w.home)
        interior = w.region >= 0
        assert np.isfinite(dist[interior & (w.grid == FREE)]).all()


def test_evolution_is_independent_of_time_chunking():
    cfg = replace(CFG, change_scale=4.0)
    a, b = World(cfg, 7), World(cfg, 7)
    a.advance(1000.0)
    for _ in range(1000):
        b.advance(1.0)
    assert np.array_equal(a.obj_pos, b.obj_pos)
    assert np.array_equal(a.door_open_state, b.door_open_state)


def test_static_world_never_changes():
    w = World(replace(CFG, change_scale=0.0), 3)
    before = w.obj_pos.copy(), w.door_open_state.copy()
    w.advance(1e6)
    assert np.array_equal(before[0], w.obj_pos) and np.array_equal(before[1], w.door_open_state)


def test_churn_balanced_dynamics_spread_objects_over_rooms():
    """Destinations proportional to rate make the stationary room distribution uniform."""
    cfg = replace(CFG, change_scale=4.0, n_kinds=10, per_kind=4)
    w = World(cfg, 11)
    counts = np.zeros(cfg.n_rooms)
    for _ in range(400):
        w.advance(500.0)
        counts += np.bincount(w.obj_room, minlength=cfg.n_rooms)
    frac = counts / counts.sum()
    assert frac.max() < 3.0 / cfg.n_rooms  # no room hoards objects


def test_walls_block_vision():
    w = World(CFG, 0)
    obs = w.observe()
    seen = set(zip(obs["ys"].tolist(), obs["xs"].tolist()))
    assert w.home in seen
    for y, x in seen:
        line = _bresenham(y - w.home[0], x - w.home[1])
        for ly, lx in line:
            assert w.transparent(w.home[0] + ly, w.home[1] + lx)


def test_bresenham_endpoints_excluded():
    assert _bresenham(0, 3) == [(0, 1), (0, 2)]
    assert _bresenham(2, 2) == [(1, 1)]
    assert _bresenham(0, 1) == []


def test_closed_door_is_impassable():
    for seed in range(20):
        w = World(CFG, seed)
        if len(w.door_cells):
            y, x = w.door_cells[0]
            w.door_open_map[y, x] = False
            assert w.grid[y, x] == DOOR and not w.passable(y, x)
            return
    raise AssertionError("no world with a door found")
