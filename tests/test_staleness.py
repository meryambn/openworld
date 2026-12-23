import numpy as np
import pytest

from openworld.staleness import LOG_LAMBDA_GRID, GridBayes, fixed, naive, oracle


def test_point_rate_formulas():
    m = fixed(0.01, 3)
    r, dt = np.array([0, 1]), np.array([10.0, 100.0])
    assert np.allclose(m.p_survive(r, dt), np.exp(-0.01 * dt))
    assert np.allclose(m.p_door_same(r, dt), 0.5 * (1 + np.exp(-0.02 * dt)))
    assert np.allclose(naive(3).p_survive(r, dt), 1.0)
    assert np.allclose(oracle(np.array([0.0, 1.0])).p_survive(r, dt), [1.0, np.exp(-100.0)])


@pytest.mark.parametrize("true_rate", [3e-4, 3e-3, 2e-2])
def test_posterior_concentrates_on_true_rate(true_rate):
    rng = np.random.default_rng(0)
    m = GridBayes(1)
    dt = rng.uniform(20, 800, size=400)
    survived = rng.random(400) < np.exp(-true_rate * dt)
    m.observe_objects(np.zeros(400, dtype=int), dt, survived)
    assert abs(m.mean_log_rate(0) - np.log(true_rate)) < 0.4


def test_door_evidence_moves_posterior():
    m = GridBayes(1)
    before = m.mean_log_rate(0)
    m.observe_doors(np.zeros(50, dtype=int), np.full(50, 300.0), np.ones(50, dtype=bool))
    assert m.mean_log_rate(0) < before  # doors that never flip imply a slow room


def test_prior_only_does_not_update_but_records_evidence():
    prior = lambda a: -0.5 * ((LOG_LAMBDA_GRID - np.log(1e-3)) / 0.5) ** 2
    m = GridBayes(2, prior_fn=prior, update=False)
    m.see_region(0, np.zeros(4))
    p0 = m.p_survive(np.array([0]), np.array([400.0]))
    m.observe_objects(np.zeros(20, dtype=int), np.full(20, 400.0), np.zeros(20, dtype=bool))
    assert np.allclose(p0, m.p_survive(np.array([0]), np.array([400.0])))
    assert np.abs(m.loglik[0]).sum() > 0


def test_probabilities_are_valid():
    m = GridBayes(4)
    p = m.p_survive(np.arange(4), np.array([0.0, 1.0, 100.0, 1e5]))
    assert ((p >= 0) & (p <= 1)).all() and np.isclose(p[0], 1.0)
    q = m.p_door_same(np.arange(4), np.array([0.0, 1.0, 100.0, 1e5]))
    assert ((q >= 0.5 - 1e-9) & (q <= 1)).all()
