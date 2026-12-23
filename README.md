# OpenWorld: Persistent World Models for Autonomous Exploration in Non-Stationary Environments

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)
[![paper](../../actions/workflows/paper.yml/badge.svg)](../../actions/workflows/paper.yml)

> **How much should an agent trust its memory of a world that keeps changing while it is away, and how accurate does that trust need to be?**

An agent that revisits the same environment should not re-explore it from scratch every time, but a confident memory of where something *used to be* sends it on wasted trips. This repository contains:

- **OpenWorld-Grid**: a procedurally generated, partially observable, multi-room world that **persists across episodes** while objects relocate and doors open and close at **room-specific rates**. Rates are correlated with each room's appearance, and world histories are simulated exactly and independently of the agent, so every method faces the same history.
- **A staleness-aware persistent world model**: a memory of *what* was seen and *when*, plus exact **per-room Bayesian inference over change rates**. Every memory becomes a calibrated probability of still being true.
- **An amortised volatility prior**: an MLP that predicts a room's volatility from its appearance. It is trained by **empirical Bayes on the agent's own revisit evidence** and never sees ground-truth rates.
- **A full empirical study**: 6 non-stationarity levels × 50 test worlds × 40 episodes, with paired bootstrap confidence intervals. 📄 **Paper: [paper/openworld.pdf](paper/openworld.pdf)** (LaTeX source in [`paper/`](paper/), rebuilt by CI on every push).

## Key findings

<p align="center"><img src="paper/figures/steps_vs_scale.png" width="48%"> <img src="paper/figures/sensitivity.png" width="44%"></p>

| at change scale c = 1 | steps to target | success | false memories / episode |
|---|---|---|---|
| Episodic (memory wiped each episode) | 77.7 | 98.7% | 0.02 |
| Naive persistence (memory trusted forever) | **115.0** | 75.2% | 0.64 |
| Fixed decay (tuned) | 58.8 | 99.2% | 0.66 |
| Bayes (per-room change rates) | 60.2 | 98.5% | 0.65 |
| Bayes + learned appearance prior | 59.8 | 98.4% | 0.57 |
| Oracle (true rates) | 60.4 | 98.6% | 0.59 |

1. **Blind trust in memory is worse than having no memory.** As soon as the world changes, naive persistence takes more steps than the memoryless agent and fails a quarter of its episodes.
2. **Staleness-aware memory beats both at every level of change.** At c = 1 it is 17.9 steps faster than the memoryless agent (95% CI [14.0, 21.9]).
3. **Online per-room Bayes stays within about 2 steps of an oracle** that knows the true rates. Its survival predictions are well calibrated: Brier score 0.126, against 0.664 for naive persistence.
4. **The learned prior *knows* volatility (zero-shot r = 0.76 with true rates) but doesn't improve decisions.**
5. **Why: there is a wide basin of near-optimal trust.** Believed rates anywhere within ×¼ to ×4 of the truth perform within 6% of the oracle. Over-trust and over-distrust are both harmful: 64× over-distrust is worse than blind trust.

**Takeaway for anyone building agents with persistent memory, including LLM agents that cache facts:** give every memory an age and a region-specific decay. Being right to within an order of magnitude matters; being precise doesn't.

## Reproduce

```bash
pip install -e ".[train,dev]"           # numpy, scipy, pandas, matplotlib (+ torch for the prior)
python scripts/run_experiments.py --workers 16   # ~22 min on a 16-core laptop CPU
python scripts/run_sensitivity.py --workers 16   # ~4 min
python scripts/make_figures.py                   # every figure + LaTeX table in paper/
pytest -q                                        # 20 tests
```

Raw per-episode results are committed in [`results/`](results/) as gzipped CSVs, so the figures can be regenerated without rerunning anything.

## Repository layout

```
openworld/env.py         OpenWorld-Grid: layout, exact event-driven dynamics, occluded partial observations
openworld/staleness.py   staleness models: naive, fixed decay, oracle, exact grid Bayes (+ learned prior)
openworld/prior.py       appearance -> volatility prior, trained by empirical Bayes (PyTorch), NumPy inference
openworld/agent.py       persistent belief map + probability-per-cost frontier/stale-cell planner
openworld/experiment.py  multi-episode evaluation, prior training, fixed-rate tuning
scripts/                 experiments, sensitivity sweep, figure/table generation
paper/                   LaTeX source, generated figures and tables
tests/                   environment invariants, Bayesian updates, planner and prior sanity checks
```

## Design notes

- **Agent-independent world histories.** Each object and door has its own random stream and event clock, so the world's evolution depends only on world time. Every method sees identical worlds; the tests check this.
- **Churn-balanced dynamics.** Objects move to rooms with probability proportional to those rooms' change rates. This keeps the stationary distribution uniform, so objects don't pile up in static rooms.
- **No ground truth in training.** The prior maximises the marginal likelihood of revisit evidence, Σ_r log Σ_λ N(log λ | f(a_r)) · L_r(λ), collected by an uninformed agent in disjoint training worlds.

## Limitations

The planner is greedy: a POMDP-style planner might extract more value from precise beliefs. Worlds are small grids with known room segmentation. Change is memoryless (Poisson), and the link between appearance and volatility is synthetic. See Section 6 of the paper.

## Citation

```bibtex
@misc{benalia2026openworld,
  title  = {OpenWorld: Persistent World Models for Autonomous Exploration in Non-Stationary Environments},
  author = {Benalia, Meriem},
  year   = {2026},
  note   = {https://github.com/meryambn/openworld}
}
```

License: MIT
