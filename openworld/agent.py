"""A belief-space exploration agent with a persistent, staleness-aware world model.

The agent keeps a map of what it has seen and *when* it saw it. A staleness
model turns "seen ``dt`` steps ago in room ``r``" into calibrated
probabilities, and the planner picks the goal with the best probability of
finding the target per unit of travel cost:

* remembered target cells:   p_survive / (d + 1)
* exploration cells (frontier or stale):  P(target within view) / (d + 1 + kappa)

where ``P(target within view) = 1 - exp(-sum of hazards in the view window)``
and the per-cell hazard is high for unknown cells, near zero for freshly seen
empty cells and grows back as observations go stale.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.ndimage import uniform_filter

from .env import ACTIONS, DOOR, FREE, WALL, WorldConfig
from .staleness import StalenessModel


def bfs(passable: np.ndarray, start: tuple[int, int]) -> tuple[np.ndarray, list[int]]:
    """4-connected BFS on a grid whose border is never passable."""
    S = passable.shape[1]
    flat = passable.ravel().tolist()
    n = len(flat)
    dist = [-1] * n
    parent = [-1] * n
    s = start[0] * S + start[1]
    dist[s] = 0
    q = deque([s])
    steps = (-S, S, -1, 1)
    while q:
        u = q.popleft()
        du = dist[u] + 1
        for st in steps:
            v = u + st
            if 0 <= v < n and dist[v] < 0 and flat[v]:
                dist[v] = du
                parent[v] = u
                q.append(v)
    d = np.asarray(dist, dtype=float).reshape(passable.shape)
    d[d < 0] = np.inf
    return d, parent


class Agent:
    def __init__(self, cfg: WorldConfig, model: StalenessModel, persistent: bool = True, name: str | None = None):
        self.cfg = cfg
        self.model = model
        self.persistent = persistent
        self.name = name or model.name
        self.rho0 = cfg.per_kind / (cfg.n_rooms * cfg.room_size**2)
        self.h0 = -np.log1p(-self.rho0)
        self.win = 2 * cfg.view_radius + 1
        self.kappa = float(cfg.view_radius)
        self.stale_threshold = 0.5
        self.commitment = 0.5
        self.calibration: list[tuple[float, bool, float]] = []
        self._alloc()

    def _alloc(self) -> None:
        S = self.cfg.size
        self.known = np.full((S, S), -1, dtype=np.int64)
        self.seen_t = np.full((S, S), -np.inf)
        self.obj = np.full((S, S), -1, dtype=np.int64)
        self.door_open = np.zeros((S, S), dtype=bool)
        self.region = np.full((S, S), -1, dtype=np.int64)
        self.seen_regions: set[int] = set()

    # ------------------------------------------------------------- episodes
    def begin_episode(self, target: int, t: float) -> None:
        if not self.persistent:
            self._alloc()
            self.model.reset()
        self.target = int(target)
        self.goal: tuple[int, int] | None = None
        self.false_memories = 0

    # ---------------------------------------------------------- perception
    def observe(self, obs: dict[str, np.ndarray], t: float, appearance: np.ndarray) -> None:
        ys, xs = obs["ys"], obs["xs"]
        for r in np.unique(obs["region"]):
            r = int(r)
            if r >= 0 and r not in self.seen_regions:
                self.seen_regions.add(r)
                self.model.see_region(r, appearance[r])

        prev_t = self.seen_t[ys, xs]
        dt = t - prev_t
        revisit = np.isfinite(prev_t) & (dt > 0)

        old_obj = self.obj[ys, xs]
        m = revisit & (old_obj >= 0)
        if m.any():
            regs = self.region[ys[m], xs[m]]
            survived = obs["kind"][m] == old_obj[m]
            p = self.model.p_survive(regs, dt[m])
            long = dt[m] >= self.cfg.episode_gap / 4
            for pi, si, di in zip(p[long], survived[long], dt[m][long]):
                self.calibration.append((float(pi), bool(si), float(di)))
            self.false_memories += int(((old_obj[m] == self.target) & ~survived).sum())
            self.model.observe_objects(regs, dt[m], survived)

        md = revisit & (self.known[ys, xs] == DOOR)
        if md.any():
            same = obs["door_open"][md] == self.door_open[ys[md], xs[md]]
            self.model.observe_doors(self.region[ys[md], xs[md]], dt[md], same)

        self.known[ys, xs] = obs["cell"]
        self.obj[ys, xs] = obs["kind"]
        self.door_open[ys, xs] = obs["door_open"]
        self.region[ys, xs] = obs["region"]
        self.seen_t[ys, xs] = t

    # ------------------------------------------------------------- planning
    def _p_survive_map(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        seen = (self.known == FREE) | (self.known == DOOR)
        ys, xs = np.nonzero(seen)
        dt = t - self.seen_t[ys, xs]
        ps = np.ones(len(ys))
        stale = dt > 0
        if stale.any():
            ps[stale] = self.model.p_survive(self.region[ys[stale], xs[stale]], dt[stale])
        return ys, xs, ps

    def act(self, pos: tuple[int, int], t: float, rng: np.random.Generator) -> int:
        known = self.known
        passable = known != WALL
        dys, dxs = np.nonzero(known == DOOR)
        if len(dys):
            ps_door = self.model.p_door_same(self.region[dys, dxs], t - self.seen_t[dys, dxs])
            p_open = np.where(self.door_open[dys, dxs], ps_door, 1.0 - ps_door)
            passable[dys, dxs] = p_open >= 0.5
        dist, parent = bfs(passable, pos)

        h = np.zeros(known.shape)
        h[known < 0] = self.h0
        ys, xs, ps = self._p_survive_map(t)
        is_t = self.obj[ys, xs] == self.target
        h[ys, xs] = np.where(is_t, -np.log(np.clip(1.0 - ps, 1e-6, 1.0)), self.h0 * (1.0 - ps))
        window = uniform_filter(h, size=self.win, mode="constant") * self.win**2
        v_explore = -np.expm1(-window)

        unknown = known < 0
        near_unknown = np.zeros_like(unknown)
        near_unknown[1:, :] |= unknown[:-1, :]
        near_unknown[:-1, :] |= unknown[1:, :]
        near_unknown[:, 1:] |= unknown[:, :-1]
        near_unknown[:, :-1] |= unknown[:, 1:]
        cand = np.zeros_like(unknown)
        cand[ys, xs] = (~is_t) & (ps <= 1.0 - self.stale_threshold)  # stale: more likely changed than not
        cand |= near_unknown & ((known == FREE) | (known == DOOR))  # frontier

        score = np.full(known.shape, -np.inf)
        score[cand] = v_explore[cand] / (dist[cand] + 1.0 + self.kappa)
        ty, tx = ys[is_t], xs[is_t]
        if len(ty):
            score[ty, tx] = np.maximum(score[ty, tx], ps[is_t] / (dist[ty, tx] + 1.0))
        score[~np.isfinite(dist)] = -np.inf
        score[pos] = -np.inf

        best = np.unravel_index(int(np.argmax(score)), score.shape)
        if not np.isfinite(score[best]):
            return int(rng.integers(4))
        if self.goal is not None and self.goal != pos and np.isfinite(score[self.goal]):
            if score[self.goal] >= self.commitment * score[best]:
                best = self.goal
        self.goal = (int(best[0]), int(best[1]))

        S = known.shape[1]
        v = self.goal[0] * S + self.goal[1]
        s = pos[0] * S + pos[1]
        while parent[v] != s:
            v = parent[v]
        delta = (v // S - pos[0], v % S - pos[1])
        for a, (dy, dx) in enumerate(ACTIONS):
            if (dy, dx) == delta:
                return a
        return int(rng.integers(4))
