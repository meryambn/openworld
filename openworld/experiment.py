"""Experiment runner: multi-episode evaluation of agent variants on persistent worlds."""

from __future__ import annotations

from dataclasses import replace
from multiprocessing import Pool

import numpy as np

from .agent import Agent
from .env import World, WorldConfig
from .prior import VolatilityPrior, fit_prior
from .staleness import LAMBDA_GRID, GridBayes, fixed, naive, oracle

VARIANTS = ("episodic", "naive", "fixed", "bayes", "prior-only", "bayes+prior", "oracle")
TRAIN_SEED_OFFSET = 100_000  # training worlds never overlap with test worlds


def make_agent(variant: str, cfg: WorldConfig, world: World, prior=None, fixed_rate=None) -> Agent:
    R = cfg.n_rooms
    if variant == "episodic":
        return Agent(cfg, naive(R), persistent=False, name="episodic")
    if variant == "naive":
        return Agent(cfg, naive(R))
    if variant == "fixed":
        return Agent(cfg, fixed(fixed_rate, R))
    if variant == "oracle":
        return Agent(cfg, oracle(world.rate))
    if variant.startswith("scaled-oracle:"):  # true rates multiplied by a misspecification factor
        m = float(variant.split(":")[1])
        return Agent(cfg, oracle(world.rate * m), name=variant)
    if variant == "bayes":
        return Agent(cfg, GridBayes(R))
    if variant == "prior-only":
        return Agent(cfg, GridBayes(R, prior_fn=prior, update=False))
    if variant == "bayes+prior":
        return Agent(cfg, GridBayes(R, prior_fn=prior, update=True))
    raise ValueError(variant)


def run_world(job: dict) -> dict:
    cfg: WorldConfig = job["cfg"]
    seed: int = job["seed"]
    world = World(cfg, seed)
    agent = make_agent(job["variant"], cfg, world, job.get("prior"), job.get("fixed_rate"))
    task_rng = np.random.default_rng([seed, 3])
    act_rng = np.random.default_rng([seed, 4])
    slot = cfg.budget + cfg.episode_gap
    rows = []
    for e in range(job["episodes"]):
        world.advance_to(e * slot)
        target = int(task_rng.integers(cfg.n_kinds))
        world.begin_episode(target)
        agent.begin_episode(target, world.t)
        steps, success = cfg.budget, False
        for k in range(cfg.budget):
            agent.observe(world.observe(), world.t, world.appearance)
            if world.at_target():
                steps, success = k, True
                break
            if world.step(agent.act(world.pos, world.t, act_rng)):
                steps, success = k + 1, True
                break
        rows.append(
            dict(
                variant=job.get("label", job["variant"]),
                seed=seed,
                episode=e,
                success=success,
                steps=steps,
                false_memories=agent.false_memories,
                change_scale=cfg.change_scale,
            )
        )
    out = {"rows": rows, "calibration": agent.calibration, "label": job.get("label", job["variant"])}
    if isinstance(agent.model, GridBayes) and job.get("collect_rooms"):
        rooms = sorted(agent.seen_regions)
        out["appearance"] = world.appearance[rooms]
        out["loglik"] = agent.model.loglik[rooms]
        out["true_log_rate"] = np.log(np.maximum(world.rate[rooms], 1e-300))
        out["post_mean_log_rate"] = np.array([agent.model.mean_log_rate(r) for r in rooms])
    return out


def run_jobs(jobs: list[dict], workers: int) -> list[dict]:
    if workers <= 1:
        return [run_world(j) for j in jobs]
    with Pool(workers) as pool:
        return pool.map(run_world, jobs, chunksize=1)


def train_prior(cfg: WorldConfig, n_worlds: int, episodes: int, workers: int, seed0: int = 0):
    """Collect revisit evidence with an uninformed Bayesian agent on training worlds, then fit."""
    jobs = [
        dict(cfg=cfg, seed=TRAIN_SEED_OFFSET + seed0 + i, variant="bayes", episodes=episodes, collect_rooms=True)
        for i in range(n_worlds)
    ]
    res = run_jobs(jobs, workers)
    A = np.concatenate([r["appearance"] for r in res])
    L = np.concatenate([r["loglik"] for r in res])
    prior, hist = fit_prior(A, L)
    return prior, hist, res


def tune_fixed_rate(cfg: WorldConfig, n_worlds: int, episodes: int, workers: int, seed0: int = 50_000) -> float:
    """Pick the single global decay rate that minimises mean steps on training worlds."""
    candidates = np.exp(np.linspace(np.log(1e-4), np.log(3e-2), 8))
    jobs = []
    for lam in candidates:
        for i in range(n_worlds):
            jobs.append(
                dict(cfg=cfg, seed=TRAIN_SEED_OFFSET + seed0 + i, variant="fixed", fixed_rate=float(lam),
                     episodes=episodes, label=f"{lam:.6g}")
            )
    res = run_jobs(jobs, workers)
    score = {}
    for r in res:
        score.setdefault(r["label"], []).extend(x["steps"] for x in r["rows"])
    best = min(score, key=lambda k: np.mean(score[k]))
    return float(best)


__all__ = [
    "VARIANTS", "make_agent", "run_world", "run_jobs", "train_prior", "tune_fixed_rate",
    "VolatilityPrior", "LAMBDA_GRID", "replace",
]
