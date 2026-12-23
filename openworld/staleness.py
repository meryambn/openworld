"""Staleness models: how much should a remembered observation be trusted?

Every model answers two questions for a remembered cell in region ``r`` that
was last observed ``dt`` steps ago:

* ``p_survive``: probability that a remembered object is still there, and
* ``p_door_same``: probability that a remembered door is in the same state.

Both follow from a per-region change rate lambda: objects leave as a Poisson
process (survival ``exp(-lambda dt)``) and doors flip as a Poisson process
(same state with probability ``(1 + exp(-2 lambda dt)) / 2``). The models
differ only in what they believe about lambda.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

LOG_LAMBDA_GRID = np.linspace(np.log(1e-5), np.log(0.3), 48)
LAMBDA_GRID = np.exp(LOG_LAMBDA_GRID)


class StalenessModel:
    name = "base"

    def reset(self) -> None:
        """Forget everything learned (used by episodic agents)."""

    def see_region(self, region: int, appearance: np.ndarray) -> None:
        """Called the first time the agent observes a region."""

    def p_survive(self, regions: np.ndarray, dt: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def p_door_same(self, regions: np.ndarray, dt: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def observe_objects(self, regions: np.ndarray, dt: np.ndarray, survived: np.ndarray) -> None:
        """Evidence: an object seen ``dt`` ago is (or is not) still in place."""

    def observe_doors(self, regions: np.ndarray, dt: np.ndarray, same: np.ndarray) -> None:
        """Evidence: a door seen ``dt`` ago is (or is not) in the same state."""


class PointRate(StalenessModel):
    """A fixed, known rate per region (naive: 0, fixed-decay: constant, oracle: true)."""

    def __init__(self, rates: np.ndarray | float, n_regions: int, name: str = "point"):
        self.rates = np.broadcast_to(np.asarray(rates, dtype=float), (n_regions,)).copy()
        self.name = name

    def p_survive(self, regions, dt):
        return np.exp(-self.rates[regions] * dt)

    def p_door_same(self, regions, dt):
        return 0.5 * (1.0 + np.exp(-2.0 * self.rates[regions] * dt))


def naive(n_regions: int) -> PointRate:
    return PointRate(0.0, n_regions, name="naive")


def fixed(rate: float, n_regions: int) -> PointRate:
    return PointRate(rate, n_regions, name="fixed")


def oracle(true_rates: np.ndarray) -> PointRate:
    return PointRate(true_rates, len(true_rates), name="oracle")


def uniform_log_prior() -> np.ndarray:
    return np.full(len(LAMBDA_GRID), -np.log(len(LAMBDA_GRID)))


class GridBayes(StalenessModel):
    """Exact Bayesian inference over a discretised per-region change rate.

    ``prior_fn(appearance) -> log weights over LAMBDA_GRID`` lets a learned
    model supply a region-specific prior from what the room looks like; with
    ``prior_fn=None`` every region starts from a log-uniform prior. With
    ``update=False`` the posterior is never updated (prior-only ablation).
    """

    def __init__(
        self,
        n_regions: int,
        prior_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        update: bool = True,
        name: str | None = None,
    ):
        self.n_regions = n_regions
        self.prior_fn = prior_fn
        self.update = update
        self.name = name or ("bayes" if prior_fn is None else ("bayes+prior" if update else "prior-only"))
        self.reset()

    def reset(self) -> None:
        self.logpost = np.tile(uniform_log_prior(), (self.n_regions, 1))
        self.loglik = np.zeros_like(self.logpost)  # accumulated evidence only (for meta-learning)
        self._app: dict[int, np.ndarray] = {}

    def see_region(self, region, appearance):
        if region in self._app:
            return
        self._app[region] = np.asarray(appearance, dtype=float)
        if self.prior_fn is not None:
            self.logpost[region] = self.prior_fn(self._app[region]) + self.loglik[region]

    def weights(self, regions: np.ndarray) -> np.ndarray:
        lp = self.logpost[regions]
        lp = lp - lp.max(axis=1, keepdims=True)
        w = np.exp(lp)
        return w / w.sum(axis=1, keepdims=True)

    def p_survive(self, regions, dt):
        w = self.weights(regions)
        return (w * np.exp(-np.outer(dt, LAMBDA_GRID))).sum(axis=1)

    def p_door_same(self, regions, dt):
        w = self.weights(regions)
        return (w * 0.5 * (1.0 + np.exp(-2.0 * np.outer(dt, LAMBDA_GRID)))).sum(axis=1)

    def mean_log_rate(self, region: int) -> float:
        return float(self.weights(np.array([region]))[0] @ LOG_LAMBDA_GRID)

    def _accumulate(self, regions: np.ndarray, ll: np.ndarray) -> None:
        np.add.at(self.loglik, regions, ll)
        if self.update:
            np.add.at(self.logpost, regions, ll)
            for r in np.unique(regions):
                self.logpost[r] -= self.logpost[r].max()

    def observe_objects(self, regions, dt, survived):
        if len(regions) == 0:
            return
        x = np.outer(dt, LAMBDA_GRID)
        ll = np.where(survived[:, None], -x, np.log(-np.expm1(-x)))
        self._accumulate(regions, ll)

    def observe_doors(self, regions, dt, same):
        if len(regions) == 0:
            return
        x = 2.0 * np.outer(dt, LAMBDA_GRID)
        p_same = 0.5 * (1.0 + np.exp(-x))
        ll = np.where(same[:, None], np.log(p_same), np.log(0.5 * -np.expm1(-x)))
        self._accumulate(regions, ll)
