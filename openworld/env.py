"""OpenWorld-Grid: a persistent, non-stationary, partially observable gridworld.

The world is a lattice of rooms connected by permanent passages and toggling
doors. Objects of several kinds live inside rooms and relocate over time as a
Poisson process whose rate depends on the room they are in. Every room has a
semantic *type* that sets the order of magnitude of its change rate, and an
*appearance* vector that is a noisy function of that type. The world persists
across episodes: between two episodes, world time advances by ``episode_gap``
steps while the agent is away.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

FREE, WALL, DOOR = 0, 1, 2
ACTIONS = np.array([(-1, 0), (1, 0), (0, -1), (0, 1)], dtype=np.int64)

# Type prototypes are global (shared by every world) so that what is learned
# about "how fast a room of this look changes" can transfer to new worlds.
_PROTO_RNG_SEED = 0xC0FFEE


@dataclass(frozen=True)
class WorldConfig:
    rooms_per_side: int = 4
    room_size: int = 7
    n_room_types: int = 4
    # natural log of the per-step relocation rate for each room type
    type_log_rates: tuple[float, ...] = (-8.5, -6.9, -5.5, -4.1)
    rate_jitter: float = 0.4  # per-room log-normal deviation from the type rate
    change_scale: float = 1.0  # global multiplier on every rate (0 = static world)
    n_kinds: int = 5
    per_kind: int = 2
    extra_door_prob: float = 0.5
    view_radius: int = 3
    appearance_dim: int = 8
    appearance_signal: float = 1.0
    appearance_noise: float = 0.6
    episode_gap: int = 400
    budget: int = 300

    @property
    def size(self) -> int:
        return self.rooms_per_side * (self.room_size + 1) + 1

    @property
    def n_rooms(self) -> int:
        return self.rooms_per_side**2

    @property
    def n_objects(self) -> int:
        return self.n_kinds * self.per_kind


def type_prototypes(n_types: int, dim: int) -> np.ndarray:
    return np.random.default_rng(_PROTO_RNG_SEED).normal(size=(n_types, dim))


def _bresenham(dy: int, dx: int) -> list[tuple[int, int]]:
    """Cells strictly between (0,0) and (dy,dx) on a Bresenham line."""
    cells = []
    y, x = 0, 0
    sy, sx = (1 if dy > 0 else -1), (1 if dx > 0 else -1)
    ady, adx = abs(dy), abs(dx)
    err = adx - ady
    while (y, x) != (dy, dx):
        e2 = 2 * err
        if e2 > -ady:
            err -= ady
            x += sx
        if e2 < adx:
            err += adx
            y += sy
        if (y, x) != (dy, dx):
            cells.append((y, x))
    return cells


@lru_cache(maxsize=8)
def view_offsets(radius: int) -> list[tuple[int, int, tuple[tuple[int, int], ...]]]:
    out = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            out.append((dy, dx, tuple(_bresenham(dy, dx))))
    # nearest first so that callers can stop early if they want
    out.sort(key=lambda t: max(abs(t[0]), abs(t[1])))
    return out


class World:
    """A single persistent world instance."""

    def __init__(self, cfg: WorldConfig, seed: int):
        self.cfg = cfg
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        rng = self.rng
        n, s, S = cfg.rooms_per_side, cfg.room_size, cfg.size

        self.grid = np.full((S, S), WALL, dtype=np.int8)
        self.region = np.full((S, S), -1, dtype=np.int32)
        self.room_cells: list[np.ndarray] = []
        for i in range(n):
            for j in range(n):
                y0, x0 = 1 + i * (s + 1), 1 + j * (s + 1)
                self.grid[y0 : y0 + s, x0 : x0 + s] = FREE
                self.region[y0 : y0 + s, x0 : x0 + s] = i * n + j
                ys, xs = np.mgrid[y0 : y0 + s, x0 : x0 + s]
                self.room_cells.append(np.stack([ys.ravel(), xs.ravel()], 1))

        R = cfg.n_rooms
        self.room_type = rng.integers(cfg.n_room_types, size=R)
        log_rate = np.asarray(cfg.type_log_rates)[self.room_type] + rng.normal(0.0, cfg.rate_jitter, R)
        self.base_rate = np.exp(log_rate)
        self.rate = self.base_rate * cfg.change_scale
        proto = type_prototypes(cfg.n_room_types, cfg.appearance_dim)
        self.appearance = cfg.appearance_signal * proto[self.room_type] + cfg.appearance_noise * rng.normal(
            size=(R, cfg.appearance_dim)
        )

        self._build_connections()
        self._place_objects()
        r_home = int(rng.integers(R))
        c = self.room_cells[r_home]
        self.home = tuple(int(v) for v in c[len(c) // 2])
        self.t = 0.0
        self.pos = self.home
        self.target = 0

    # ------------------------------------------------------------------ build
    def _build_connections(self) -> None:
        cfg, rng = self.cfg, self.rng
        n, s = cfg.rooms_per_side, cfg.room_size
        edges = []
        for i in range(n):
            for j in range(n):
                if j + 1 < n:
                    edges.append((i * n + j, i * n + j + 1, "h", i, j))
                if i + 1 < n:
                    edges.append((i * n + j, (i + 1) * n + j, "v", i, j))
        order = rng.permutation(len(edges))
        parent = list(range(cfg.n_rooms))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        door_cells, door_region, door_open = [], [], []
        for k in order:
            a, b, kind, i, j = edges[k]
            off = int(rng.integers(s))
            if kind == "h":  # wall column between (i,j) and (i,j+1)
                cell = (1 + i * (s + 1) + off, (j + 1) * (s + 1))
            else:  # wall row between (i,j) and (i+1,j)
                cell = ((i + 1) * (s + 1), 1 + j * (s + 1) + off)
            ra, rb = find(a), find(b)
            if ra != rb:  # spanning-tree edge: a permanent passage
                parent[ra] = rb
                self.grid[cell] = FREE
                self.region[cell] = a
            elif rng.random() < cfg.extra_door_prob:
                self.grid[cell] = DOOR
                r = a if rng.random() < 0.5 else b
                self.region[cell] = r
                door_cells.append(cell)
                door_region.append(r)
                door_open.append(bool(rng.random() < 0.5))
        self.door_cells = np.array(door_cells, dtype=np.int64).reshape(-1, 2)
        self.door_region = np.array(door_region, dtype=np.int64)
        self.door_open_state = np.array(door_open, dtype=bool)
        self.door_open_map = np.zeros_like(self.grid, dtype=bool)
        for (y, x), o in zip(self.door_cells, self.door_open_state):
            self.door_open_map[y, x] = o

    def _place_objects(self) -> None:
        cfg = self.cfg
        N = cfg.n_objects
        self.obj_kind = np.repeat(np.arange(cfg.n_kinds), cfg.per_kind)
        self.obj_pos = np.zeros((N, 2), dtype=np.int64)
        self.obj_room = np.zeros(N, dtype=np.int64)
        self.obj_map = np.full(self.grid.shape, -1, dtype=np.int64)
        # One random stream per object and per door: the world's evolution is then a
        # function of world time only, independent of what the agent does or how
        # time is chunked, so every agent variant faces the same world history.
        self.obj_rng = [np.random.default_rng([self.seed, 1, o]) for o in range(N)]
        self.door_rng = [np.random.default_rng([self.seed, 2, d]) for d in range(len(self.door_cells))]
        total = self.rate.sum()
        self.p_dest = self.rate / total if total > 0 else np.full(cfg.n_rooms, 1.0 / cfg.n_rooms)
        uniform = np.full(cfg.n_rooms, 1.0 / cfg.n_rooms)
        self.next_obj_event = np.full(N, np.inf)
        for o in range(N):
            self._relocate(o, uniform, first=True)
            self.next_obj_event[o] = self._draw_wait(self.obj_rng[o], self.rate[self.obj_room[o]])
        self.next_door_event = np.array(
            [self._draw_wait(self.door_rng[d], self.rate[r]) for d, r in enumerate(self.door_region)]
        )

    @staticmethod
    def _draw_wait(rng: np.random.Generator, lam: float) -> float:
        return rng.exponential(1.0 / lam) if lam > 0 else np.inf

    def _relocate(self, o: int, p_room: np.ndarray, first: bool = False) -> None:
        rng = self.obj_rng[o]
        if not first:
            y, x = self.obj_pos[o]
            self.obj_map[y, x] = -1
        for _ in range(64):
            r = int(rng.choice(len(p_room), p=p_room))
            cells = self.room_cells[r]
            y, x = cells[rng.integers(len(cells))]
            if self.obj_map[y, x] < 0:
                break
        self.obj_pos[o] = (y, x)
        self.obj_room[o] = r
        self.obj_map[y, x] = o

    # --------------------------------------------------------------- dynamics
    def advance(self, dt: float) -> None:
        """Advance world time by ``dt`` steps.

        Exact event-driven simulation: each object relocates at rate
        ``rate[room]``; the destination room is drawn with probability
        proportional to its rate (churn-balanced dynamics, whose stationary
        distribution is uniform over rooms). Doors flip at their room's rate.
        """
        if dt <= 0:
            return
        t_end = self.t + dt
        # process object events in time order so that occupancy checks are consistent
        while True:
            o = int(np.argmin(self.next_obj_event))
            te = self.next_obj_event[o]
            if te > t_end:
                break
            self._relocate(o, self.p_dest)
            self.next_obj_event[o] = te + self._draw_wait(self.obj_rng[o], self.rate[self.obj_room[o]])
        for d in range(len(self.door_cells)):
            while self.next_door_event[d] <= t_end:
                self.door_open_state[d] = not self.door_open_state[d]
                y, x = self.door_cells[d]
                self.door_open_map[y, x] = self.door_open_state[d]
                self.next_door_event[d] += self._draw_wait(self.door_rng[d], self.rate[self.door_region[d]])
        self.t = t_end

    def advance_to(self, t: float) -> None:
        self.advance(t - self.t)

    # ------------------------------------------------------------ interaction
    def passable(self, y: int, x: int) -> bool:
        g = self.grid[y, x]
        return g == FREE or (g == DOOR and bool(self.door_open_map[y, x]))

    def transparent(self, y: int, x: int) -> bool:
        return self.passable(y, x)

    def observe(self) -> dict[str, np.ndarray]:
        """Cells visible from the agent (Chebyshev radius, wall occlusion)."""
        S = self.cfg.size
        py, px = self.pos
        ys, xs = [], []
        for dy, dx, line in view_offsets(self.cfg.view_radius):
            y, x = py + dy, px + dx
            if not (0 <= y < S and 0 <= x < S):
                continue
            ok = True
            for ly, lx in line:
                if not self.transparent(py + ly, px + lx):
                    ok = False
                    break
            if ok:
                ys.append(y)
                xs.append(x)
        ys, xs = np.array(ys), np.array(xs)
        obj = self.obj_map[ys, xs]
        kind = np.where(obj >= 0, self.obj_kind[np.maximum(obj, 0)], -1)
        return {
            "ys": ys,
            "xs": xs,
            "cell": self.grid[ys, xs].astype(np.int64),
            "door_open": self.door_open_map[ys, xs].copy(),
            "kind": kind,
            "region": self.region[ys, xs].astype(np.int64),
        }

    def begin_episode(self, target: int) -> None:
        self.pos = self.home
        self.target = int(target)

    def at_target(self) -> bool:
        o = self.obj_map[self.pos]
        return bool(o >= 0 and self.obj_kind[o] == self.target)

    def step(self, action: int) -> bool:
        dy, dx = ACTIONS[action]
        y, x = self.pos[0] + int(dy), self.pos[1] + int(dx)
        if self.passable(y, x):
            self.pos = (y, x)
        hit = self.at_target()
        self.advance(1.0)
        return hit
