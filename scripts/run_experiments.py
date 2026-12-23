"""Run every experiment reported in the paper and write raw results to results/.

    python scripts/run_experiments.py --workers 16            # full run
    python scripts/run_experiments.py --quick --workers 4      # smoke test
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd

from openworld.env import WorldConfig
from openworld.experiment import run_jobs, train_prior, tune_fixed_rate

ROOT = Path(__file__).resolve().parents[1]


def evaluate(cfg, variants, seeds, episodes, workers, prior=None, fixed_rate=None, label_suffix=""):
    jobs = [
        dict(cfg=cfg, seed=s, variant=v, episodes=episodes, prior=prior, fixed_rate=fixed_rate,
             label=v + label_suffix, collect_rooms=v in ("bayes", "bayes+prior", "prior-only"))
        for v in variants for s in seeds
    ]
    return run_jobs(jobs, workers)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    q = args.quick
    scales = [0.0, 1.0, 4.0] if q else [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    n_test = 4 if q else 50
    episodes = 12 if q else 40
    n_train = 3 if q else 10
    test_seeds = list(range(n_test))
    variants = ["episodic", "naive", "fixed", "bayes", "prior-only", "bayes+prior", "oracle"]
    base = WorldConfig()
    t0 = time.time()
    log = {"config": base.__dict__ | {"scales": scales, "n_test": n_test, "episodes": episodes, "n_train": n_train}}

    # ---------------------------------------------------------- per-scale training
    priors, fixed_rates = {}, {}
    for sc in scales:
        cfg = replace(base, change_scale=sc)
        priors[sc], hist, _ = train_prior(cfg, n_train, episodes, args.workers)
        fixed_rates[sc] = tune_fixed_rate(cfg, 2 if q else 4, 10 if q else 20, args.workers)
        log.setdefault("fixed_rate", {})[str(sc)] = fixed_rates[sc]
        log.setdefault("prior_final_nll", {})[str(sc)] = hist[-1]
        print(f"[train] scale={sc} fixed_rate={fixed_rates[sc]:.3g} prior_nll={hist[-1]:.3f} ({time.time()-t0:.0f}s)", flush=True)
    for sc, p in priors.items():
        p.save(args.out / f"prior_scale{sc}.npz")

    # ------------------------------------------------------------- main experiment
    rows, calib, rooms = [], [], []
    for sc in scales:
        cfg = replace(base, change_scale=sc)
        res = evaluate(cfg, variants, test_seeds, episodes, args.workers, prior=priors[sc], fixed_rate=fixed_rates[sc])
        # prior trained at scale 1 and deployed at a different scale (misspecified prior)
        if sc != 1.0:
            res += evaluate(cfg, ["prior-only", "bayes+prior"], test_seeds, episodes, args.workers,
                            prior=priors[1.0], label_suffix=" (shifted)")
        for r in res:
            rows.extend(r["rows"])
            calib.extend(dict(variant=r["label"], change_scale=sc, p=p, survived=s, dt=d) for p, s, d in r["calibration"])
            if "appearance" in r:
                p = priors[sc] if "shifted" not in r["label"] else priors[1.0]
                mu, sig = p.predict(r["appearance"])
                for i in range(len(mu)):
                    rooms.append(dict(variant=r["label"], change_scale=sc, true_log_rate=r["true_log_rate"][i],
                                      prior_mu=mu[i], prior_sigma=sig[i], post_mean=r["post_mean_log_rate"][i]))
        print(f"[main] scale={sc} done ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(args.out / "main.csv.gz", index=False)
    pd.DataFrame(calib).to_csv(args.out / "calibration.csv.gz", index=False)
    pd.DataFrame(rooms).to_csv(args.out / "rooms.csv.gz", index=False)

    # ---------------------------------------------------- data efficiency of the prior
    cfg = replace(base, change_scale=1.0)
    de_rows = []
    for n in ([1, 3] if q else [1, 2, 5, 10, 20]):
        prior, _, _ = train_prior(cfg, n, episodes, args.workers, seed0=10_000)
        res = evaluate(cfg, ["prior-only", "bayes+prior"], test_seeds, episodes, args.workers, prior=prior)
        for r in res:
            for x in r["rows"]:
                de_rows.append(x | {"n_train_worlds": n})
        print(f"[data-efficiency] n_train={n} ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(de_rows).to_csv(args.out / "data_efficiency.csv.gz", index=False)

    log["wall_clock_s"] = time.time() - t0
    (args.out / "run_log.json").write_text(json.dumps(log, indent=2, default=float))
    print(f"done in {log['wall_clock_s']:.0f}s")


if __name__ == "__main__":
    main()
