"""Meta-learned volatility prior: appearance -> belief over a room's change rate.

The prior is an amortised hierarchical model. A small MLP maps a room's
appearance vector to a Normal distribution over its log change rate. It is
trained by *empirical Bayes* on the agent's own experience in training worlds:
for every room we only have the accumulated log-likelihood of the revisit
evidence over the rate grid (no ground-truth rates), and we maximise the
marginal likelihood

    sum_r log sum_g  N(log lambda_g | mu(a_r), sigma(a_r)) * L_r(lambda_g).

Training uses PyTorch; inference is plain NumPy so that the prior can be
shipped to worker processes cheaply.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .staleness import LOG_LAMBDA_GRID


@dataclass
class VolatilityPrior:
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray
    x_mean: np.ndarray
    x_std: np.ndarray

    def predict(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = (np.atleast_2d(a) - self.x_mean) / self.x_std
        h = np.tanh(x @ self.W1 + self.b1)
        out = h @ self.W2 + self.b2
        mu = out[:, 0]
        sigma = np.log1p(np.exp(out[:, 1])) + 0.05
        return mu, sigma

    def __call__(self, a: np.ndarray) -> np.ndarray:
        mu, sigma = self.predict(a)
        lp = -0.5 * ((LOG_LAMBDA_GRID - mu[0]) / sigma[0]) ** 2
        return lp - np.logaddexp.reduce(lp)

    def save(self, path) -> None:
        np.savez(path, **self.__dict__)

    @classmethod
    def load(cls, path) -> VolatilityPrior:
        d = np.load(path)
        return cls(**{k: d[k] for k in d.files})


def fit_prior(
    appearances: np.ndarray,
    logliks: np.ndarray,
    hidden: int = 32,
    steps: int = 1500,
    lr: float = 1e-2,
    weight_decay: float = 1e-3,
    seed: int = 0,
) -> tuple[VolatilityPrior, list[float]]:
    """Fit the prior by maximising the marginal likelihood of revisit evidence."""
    import torch

    torch.manual_seed(seed)
    keep = np.abs(logliks).sum(axis=1) > 0
    A = appearances[keep]
    L = logliks[keep]
    x_mean, x_std = A.mean(0), A.std(0) + 1e-6
    X = torch.tensor((A - x_mean) / x_std, dtype=torch.float32)
    LL = torch.tensor(L, dtype=torch.float32)
    grid = torch.tensor(LOG_LAMBDA_GRID, dtype=torch.float32)

    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 2))
    with torch.no_grad():  # start from a broad prior centred on the grid
        net[2].bias[0] = float(LOG_LAMBDA_GRID.mean())
        net[2].bias[1] = 2.0
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    history = []
    for _ in range(steps):
        out = net(X)
        mu = out[:, :1]
        sigma = torch.nn.functional.softplus(out[:, 1:]) + 0.05
        lp = -0.5 * ((grid[None, :] - mu) / sigma) ** 2
        lp = lp - torch.logsumexp(lp, dim=1, keepdim=True)
        loss = -torch.logsumexp(lp + LL, dim=1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(loss.item())
    W1 = net[0].weight.detach().numpy().T.copy()
    b1 = net[0].bias.detach().numpy().copy()
    W2 = net[2].weight.detach().numpy().T.copy()
    b2 = net[2].bias.detach().numpy().copy()
    return VolatilityPrior(W1, b1, W2, b2, x_mean, x_std), history
