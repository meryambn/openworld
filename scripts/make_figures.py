"""Turn results/*.csv into the figures and LaTeX tables used in the paper.

All numbers in the paper come from this script: nothing is typed by hand.
Uncertainty: 95% percentile bootstrap over test worlds (the independent unit).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = Path(os.environ.get("OW_RESULTS", ROOT / "results"))
FIG = ROOT / "paper" / "figures"
TAB = ROOT / "paper" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

ORDER = ["episodic", "naive", "fixed", "bayes", "prior-only", "bayes+prior", "oracle"]
LABEL = {
    "episodic": "Episodic (no memory)",
    "naive": "Naive persistence",
    "fixed": "Fixed decay (tuned)",
    "bayes": "Bayes (per-room)",
    "prior-only": "Learned prior only",
    "bayes+prior": "Bayes + learned prior",
    "oracle": "Oracle rates",
}
COLOR = {
    "episodic": "#8c8c8c", "naive": "#d62728", "fixed": "#ff7f0e", "bayes": "#1f77b4",
    "prior-only": "#9467bd", "bayes+prior": "#2ca02c", "oracle": "#000000",
}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def boot_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(x), size=(n, len(x)))
    m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def per_world(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.groupby(["change_scale", "variant", "seed"])[col].mean().reset_index()


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(RES / "main.csv.gz")
    summary = {}

    # ------------------------------------------------------------ main table
    pw = per_world(df, "steps")
    pws = per_world(df.assign(success=df.success.astype(float)), "success")
    pwf = per_world(df, "false_memories")
    scales = sorted(df.change_scale.unique())
    lines = []
    for v in ORDER:
        cells = []
        for sc in scales:
            x = pw[(pw.variant == v) & (pw.change_scale == sc)].steps.to_numpy()
            lo, hi = boot_ci(x)
            summary.setdefault(v, {})[str(sc)] = dict(mean_steps=float(x.mean()), ci=[lo, hi])
            cells.append(f"{x.mean():.1f}")
        lines.append(LABEL[v] + " & " + " & ".join(cells) + r" \\")
    # bold the best non-oracle entry per column
    best = {}
    for j, sc in enumerate(scales):
        vals = {v: summary[v][str(sc)]["mean_steps"] for v in ORDER if v != "oracle"}
        best[j] = min(vals, key=vals.get)
    out = []
    for v, line in zip(ORDER, lines):
        name, rest = line.split(" & ", 1)
        cells = rest.removesuffix(r" \\").split(" & ")
        cells = [rf"\textbf{{{c}}}" if best[j] == v else c for j, c in enumerate(cells)]
        out.append(name + " & " + " & ".join(cells) + r" \\")
    header = (r"\begin{tabular}{l" + "r" * len(scales) + "}\n\\toprule\n"
              + r"Change scale $c$ & " + " & ".join(f"{s:g}" for s in scales) + r" \\" + "\n\\midrule\n")
    (TAB / "main_steps.tex").write_text(header + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n")

    # success / false memories at c = 1 table
    rows = []
    for v in ORDER:
        s = pws[(pws.variant == v) & (pws.change_scale == 1.0)].success.to_numpy()
        f = pwf[(pwf.variant == v) & (pwf.change_scale == 1.0)].false_memories.to_numpy()
        st = pw[(pw.variant == v) & (pw.change_scale == 1.0)].steps.to_numpy()
        lo, hi = boot_ci(st)
        rows.append(f"{LABEL[v]} & {st.mean():.1f} [{lo:.1f}, {hi:.1f}] & {100*s.mean():.1f} & {f.mean():.2f}" + r" \\")
        summary[v]["c1_success"] = float(s.mean())
        summary[v]["c1_false_memories"] = float(f.mean())
    (TAB / "c1_detail.tex").write_text(
        "\\begin{tabular}{lrrr}\n\\toprule\nAgent & Steps [95\\% CI] & Success (\\%) & False memories / ep. \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # ------------------------------------------- figure 1: steps vs change scale
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for v in ORDER:
        m = [summary[v][str(sc)]["mean_steps"] for sc in scales]
        lo = [summary[v][str(sc)]["ci"][0] for sc in scales]
        hi = [summary[v][str(sc)]["ci"][1] for sc in scales]
        xs = np.arange(len(scales))
        ls = "--" if v == "oracle" else "-"
        ax.plot(xs, m, ls, marker="o", ms=3, color=COLOR[v], label=LABEL[v], lw=1.4)
        ax.fill_between(xs, lo, hi, color=COLOR[v], alpha=0.12, lw=0)
    ax.set_xticks(np.arange(len(scales)), [f"{s:g}" for s in scales])
    ax.set_xlabel("change scale $c$ (0 = static world)")
    ax.set_ylabel("steps to find target (mean)")
    ax.legend(fontsize=6.5, frameon=False, ncol=2)
    save(fig, "steps_vs_scale")

    # --------------------------------------- figure 2: learning curve at c = 1
    d1 = df[df.change_scale == 1.0]
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for v in ORDER:
        g = d1[d1.variant == v].groupby("episode").steps.mean()
        sm = g.rolling(5, min_periods=1).mean()
        ax.plot(sm.index, sm.values, "--" if v == "oracle" else "-", color=COLOR[v], label=LABEL[v], lw=1.3)
    ax.set_xlabel("episode index in the same persistent world")
    ax.set_ylabel("steps (5-episode moving avg.)")
    ax.legend(fontsize=6.5, frameon=False, ncol=2)
    save(fig, "learning_curve")

    # --------------------------------------------- figure 3: calibration at c = 1
    cal = pd.read_csv(RES / "calibration.csv.gz")
    cal = cal[cal.change_scale == 1.0]
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ax.plot([0, 1], [0, 1], ":", color="0.6", lw=1)
    bins = np.linspace(0, 1, 11)
    for v in ["naive", "fixed", "bayes", "bayes+prior", "oracle"]:
        c = cal[cal.variant == v]
        if len(c) == 0:
            continue
        brier = float(((c.p - c.survived.astype(float)) ** 2).mean())
        summary[v]["c1_brier"] = brier
        summary[v]["c1_n_revisits"] = int(len(c))
        b = np.clip(np.digitize(c.p, bins) - 1, 0, 9)
        xs, ys = [], []
        for k in range(10):
            sel = b == k
            if sel.sum() >= 30:
                xs.append(c.p[sel].mean())
                ys.append(c.survived[sel].mean())
        ax.plot(xs, ys, "--" if v == "oracle" else "-", marker="o", ms=3, color=COLOR[v],
                label=f"{LABEL[v]} (Brier {brier:.3f})", lw=1.3)
    ax.set_xlabel("predicted P(object still there)")
    ax.set_ylabel("observed frequency")
    ax.legend(fontsize=6, frameon=False, loc="upper left")
    save(fig, "calibration")

    # -------------------------------- figure 4: learned prior vs true room rates
    rooms = pd.read_csv(RES / "rooms.csv.gz")
    r1 = rooms[(rooms.change_scale == 1.0) & (rooms.variant == "bayes+prior")]
    rb = rooms[(rooms.change_scale == 1.0) & (rooms.variant == "bayes")]
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.8), sharey=True)
    axes[0].scatter(r1.true_log_rate, r1.prior_mu, s=4, alpha=0.4, color=COLOR["prior-only"])
    axes[0].set_title("learned prior (before any visit)", fontsize=8)
    axes[1].scatter(rb.true_log_rate, rb.post_mean, s=4, alpha=0.4, color=COLOR["bayes"], label="Bayes")
    axes[1].scatter(r1.true_log_rate, r1.post_mean, s=4, alpha=0.4, color=COLOR["bayes+prior"], label="Bayes + prior")
    axes[1].set_title("posterior after 40 episodes", fontsize=8)
    axes[1].legend(fontsize=6, frameon=False, markerscale=3)
    for ax in axes:
        lo, hi = r1.true_log_rate.min(), r1.true_log_rate.max()
        ax.plot([lo, hi], [lo, hi], ":", color="0.5", lw=1)
        ax.set_xlabel(r"true $\log\lambda_r$")
    axes[0].set_ylabel(r"estimated $\log\lambda_r$")
    corr_prior = float(np.corrcoef(r1.true_log_rate, r1.prior_mu)[0, 1])
    corr_post_b = float(np.corrcoef(rb.true_log_rate, rb.post_mean)[0, 1])
    corr_post_bp = float(np.corrcoef(r1.true_log_rate, r1.post_mean)[0, 1])
    summary["rate_recovery_c1"] = dict(prior_corr=corr_prior, bayes_post_corr=corr_post_b,
                                       bayes_prior_post_corr=corr_post_bp)
    save(fig, "rate_recovery")

    # ---------------------------------------- figure 5: misspecified prior
    shifted = df[df.variant.str.contains("shifted")]
    if len(shifted):
        fig, ax = plt.subplots(figsize=(4.2, 2.8))
        sh_scales = sorted(shifted.change_scale.unique())
        for v, base in [("prior-only", "prior-only"), ("bayes+prior", "bayes+prior")]:
            m_in = [pw[(pw.variant == base) & (pw.change_scale == s)].steps.mean() for s in sh_scales]
            m_sh = [pw[(pw.variant == f"{base} (shifted)") & (pw.change_scale == s)].steps.mean() for s in sh_scales]
            ax.plot(sh_scales, m_in, "-o", ms=3, color=COLOR[v], label=f"{LABEL[v]}: prior trained at test $c$")
            ax.plot(sh_scales, m_sh, ":s", ms=3, color=COLOR[v], label=f"{LABEL[v]}: prior trained at $c{{=}}1$")
            for s, a, b in zip(sh_scales, m_in, m_sh):
                summary.setdefault("shift", {}).setdefault(v, {})[str(s)] = dict(in_dist=float(a), shifted=float(b))
        ax.set_xscale("symlog", linthresh=0.25)
        ax.set_xticks(sh_scales, [f"{s:g}" for s in sh_scales])
        ax.set_xlabel("test change scale $c$")
        ax.set_ylabel("steps (mean)")
        ax.legend(fontsize=6, frameon=False)
        save(fig, "prior_shift")

    # ----------------------------------------- figure 6: prior data efficiency
    de_path = RES / "data_efficiency.csv.gz"
    if de_path.exists():
        de = pd.read_csv(de_path)
        g = de.groupby(["variant", "n_train_worlds", "seed"]).steps.mean().reset_index()
        fig, ax = plt.subplots(figsize=(3.6, 2.6))
        for v in ["prior-only", "bayes+prior"]:
            gg = g[g.variant == v]
            ns = sorted(gg.n_train_worlds.unique())
            m = [gg[gg.n_train_worlds == n].steps.mean() for n in ns]
            ci = [boot_ci(gg[gg.n_train_worlds == n].steps.to_numpy()) for n in ns]
            ax.errorbar(ns, m, yerr=[[a - c[0] for a, c in zip(m, ci)], [c[1] - a for a, c in zip(m, ci)]],
                        marker="o", ms=3, color=COLOR[v], label=LABEL[v], capsize=2, lw=1.2)
            summary.setdefault("data_efficiency", {})[v] = {str(n): float(a) for n, a in zip(ns, m)}
        b1 = summary["bayes"]["1.0"]["mean_steps"]
        ax.axhline(b1, color=COLOR["bayes"], ls="--", lw=1, label="Bayes (no prior)")
        ax.set_xscale("log")
        ax.set_xlabel("training worlds used to learn the prior")
        ax.set_ylabel("steps (mean, $c{=}1$)")
        ax.legend(fontsize=6, frameon=False)
        save(fig, "data_efficiency")


    # ------------------------------- figure 7: sensitivity to rate misspecification
    sens_path = RES / "sensitivity.csv.gz"
    if sens_path.exists():
        se = pd.read_csv(sens_path)
        g = se.groupby(["change_scale", "factor", "seed"]).steps.mean().reset_index()
        fig, ax = plt.subplots(figsize=(4.0, 2.7))
        factors = sorted(g.factor.unique())
        xs = np.arange(len(factors))
        for sc, col in zip(sorted(g.change_scale.unique()), ["#9ecae1", "#3182bd", "#08519c"]):
            gg = g[g.change_scale == sc]
            m = [gg[gg.factor == f].steps.mean() for f in factors]
            ci = [boot_ci(gg[gg.factor == f].steps.to_numpy()) for f in factors]
            ax.plot(xs, m, "-o", ms=3, color=col, label=f"$c={sc:g}$")
            ax.fill_between(xs, [c[0] for c in ci], [c[1] for c in ci], color=col, alpha=0.15, lw=0)
            summary.setdefault("sensitivity", {})[str(sc)] = {f"{f:g}": float(v) for f, v in zip(factors, m)}
        labels = ["0\n(naive)" if f == 0 else (f"1/{int(round(1/f))}" if f < 1 else f"{f:g}") for f in factors]
        ax.set_xticks(xs, labels)
        ax.set_xlabel("believed rate / true rate")
        ax.set_ylabel("steps (mean)")
        ax.legend(fontsize=7, frameon=False)
        save(fig, "sensitivity")

    # ---------------------------------- paired comparison: bayes+prior vs others
    paired = {}
    for sc in scales:
        a = pw[(pw.variant == "bayes+prior") & (pw.change_scale == sc)].set_index("seed").steps
        for v in ORDER:
            if v == "bayes+prior":
                continue
            b = pw[(pw.variant == v) & (pw.change_scale == sc)].set_index("seed").steps
            diff = (b - a).dropna().to_numpy()
            lo, hi = boot_ci(diff)
            paired.setdefault(str(sc), {})[v] = dict(mean_diff=float(diff.mean()), ci=[lo, hi],
                                                     win_rate=float((diff > 0).mean()))
    summary["paired_vs_bayes_prior"] = paired
    (RES / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ["rate_recovery_c1"]}, indent=2))


if __name__ == "__main__":
    main()
