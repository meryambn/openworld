"""How accurate must beliefs about volatility be? Oracle rates scaled by a factor m."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from openworld.env import WorldConfig
from openworld.experiment import run_jobs

FACTORS = [0.0, 1 / 64, 1 / 16, 1 / 4, 1.0, 4.0, 16.0, 64.0]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--worlds", type=int, default=50)
    ap.add_argument("--episodes", type=int, default=40)
    a = ap.parse_args()
    rows = []
    for sc in [0.5, 1.0, 2.0]:
        cfg = replace(WorldConfig(), change_scale=sc)
        jobs = [dict(cfg=cfg, seed=s, variant=f"scaled-oracle:{m}", episodes=a.episodes)
                for m in FACTORS for s in range(a.worlds)]
        for r in run_jobs(jobs, a.workers):
            m = float(r["label"].split(":")[1])
            rows += [x | {"factor": m} for x in r["rows"]]
        print("scale", sc, "done", flush=True)
    out = Path(__file__).resolve().parents[1] / "results" / "sensitivity.csv.gz"
    pd.DataFrame(rows).to_csv(out, index=False)
