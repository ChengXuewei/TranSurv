"""Tables (LaTeX rows) and figures (PDF) from results/<experiment>/*.json.

    python plots.py      # writes results/tables/*.tex and figures/*.pdf
"""

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from data import load_real, simulate
from run import ENC, HIGH_DIM, SIM

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
TAB = os.path.join(HERE, "results", "tables")
LOW_DIM = ["flchain", "gbsg", "metabric", "nwtco", "support"]
MODELS = ["Cox", "RSF", "DeepSurv", "DeepHit", "SurvTRACE", "CoFormerSurv", "TranSurv"]
HR_ERROR = r"log-HR error $\|\hat h-h_0\|_{\mathcal{R}}^2$"
COX_TYPE = ["Cox", "DeepSurv", "CoFormerSurv", "TranSurv"]
STYLE = {  # fixed categorical order; markers add a colour-free encoding
    "TranSurv": ("#2a78d6", "o"), "DeepSurv": ("#eb6834", "s"), "CoFormerSurv": ("#1baf7a", "^"),
    "SurvTRACE": ("#eda100", "v"), "DeepHit": ("#e87ba4", "D"), "RSF": ("#008300", "P"), "Cox": ("#6250d6", "X"),
}
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "Times New Roman"], "mathtext.fontset": "stix",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e",
                     "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6,
                     "legend.frameon": False, "pdf.fonttype": 42})


def tag(f):
    """Rerun tag of a result file <task>[.<tag>].json, or '' for the original run (task names may contain dots)."""
    base = os.path.basename(f)[:-5]
    last = base.rsplit(".", 1)[-1]
    return last if "." in base and last.isalpha() else ""


def load(exp, tags=None):
    """All result rows of an experiment. Rows of tagged reruns (<task>.<tag>.json) replace the rows of the
    same model; `tags` restricts which reruns are merged (None: all)."""
    files = sorted(glob.glob(os.path.join(HERE, "results", exp, "*.json")), key=lambda f: tag(f) != "")
    if tags is not None:
        files = [f for f in files if tag(f) in ("",) + tuple(tags)]
    df = pd.DataFrame([r for f in files for r in json.load(open(f))])
    df["key"] = df["task"].astype(str)
    df = df[~df.duplicated(["key", "model"], keep="last")].copy()
    df["setting"] = df["task"].str[0]
    df["rep"] = df["task"].apply(lambda t: tuple(t[1:]))
    if "F1" in df:  # failure mass F_1(tau) is a property of the task; per-failure log-HR error
        df["F1"] = df.groupby("key")["F1"].transform("max")
        df["Jpf"] = 2 * df["J"] / df["F1"]
    if "risk_pop" in df:
        df["gap"] = df["risk_pop"] - df["risk_fit"]
    if "risk_pop0" in df:  # generalization gap of the fit minus that of the true score (Lemma 6)
        df["cgap"] = df["gap"] - (df["risk_pop0"] - df["risk_fit0"])
    return df


def paired(df, sets, metric, a, b):
    """Mean over cohorts of the paired difference a - b, with a 95% interval from the corrected
    resampled variance within each cohort (Nadeau and Bengio, 2003; test/train ratio 1/4)."""
    w = df[df.setting.isin(sets)].pivot_table(index=["setting", "key"], columns="model", values=metric)
    d = (w[a] - w[b]).dropna().groupby(level=0)
    mean, var = d.mean(), d.apply(lambda x: (1 / len(x) + 0.25) * x.var(ddof=1))
    m, s = mean.mean(), np.sqrt(var.sum()) / len(mean)
    return m, m - 1.96 * s, m + 1.96 * s


def censoring(setting):
    kw = dict(SIM[setting])
    kw.pop("n", None)
    return 1 - simulate(100000, 0, **kw)[2].mean()


# --------------------------------------------------------------------------- tests
def diffs(df, setting, metric, a, b):
    w = df[df.setting == setting].pivot_table(index="rep", columns="model", values=metric)
    return (w[a] - w[b]).dropna().values


def pvalue(d, cv):
    """Wilcoxon signed-rank test over independent replicates; corrected resampled t-test
    (Nadeau and Bengio, 2003) over repeated 5-fold cross-validation (test/train ratio 1/4)."""
    if np.allclose(d, 0):
        return 1.0
    if not cv:
        return stats.wilcoxon(d).pvalue
    t = d.mean() / np.sqrt((1 / len(d) + 0.25) * d.var(ddof=1))
    return 2 * stats.t.sf(abs(t), len(d) - 1)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    adj[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return adj


# --------------------------------------------------------------------------- tables
def table(df, settings, labels, metric, cv, models=MODELS, ref="TranSurv", digits=3):
    """One LaTeX row per setting with mean values: bold = best, underlined = second best,
    dagger = the reference beats every other model (Holm-adjusted p < 0.05)."""
    higher = metric == "cindex"
    out = []
    for s, lab in zip(settings, labels):
        mean = df[df.setting == s].groupby("model")[metric].mean()[models].round(digits)
        order = mean.sort_values(ascending=not higher)
        others = [m for m in models if m != ref]
        p = holm([pvalue(diffs(df, s, metric, ref, m), cv) for m in others])
        wins = all((mean[ref] > mean[m]) if higher else (mean[ref] < mean[m]) for m in others) and (p < 0.05).all()
        cells = []
        for m in models:
            v = f"{mean[m]:.{digits}f}"
            v = rf"\mathbf{{{v}}}" if mean[m] == order.iloc[0] else rf"\underline{{{v}}}" if mean[m] == order.iloc[1] else v
            mark = r"^{\dagger}" if m == ref and wins else ""
            cells.append(f"${v}{mark}$")
        out.append(f"{lab} & " + " & ".join(cells) + r" \\")
    return "\n".join(out)


def ranks(df, settings, metric, models=MODELS):
    w = df[df.setting.isin(settings)].groupby(["setting", "model"])[metric].mean().unstack()[models]
    r = w.rank(axis=1, ascending=metric != "cindex")
    return r.mean(), stats.friedmanchisquare(*[w[m] for m in models]).pvalue, w


def save(name, text):
    with open(os.path.join(TAB, name + ".tex"), "w") as fh:
        fh.write(text + "\n")


# --------------------------------------------------------------------------- figures
def curve(ax, df, settings, xs, metric, models):
    for m in models:
        col, mk = STYLE[m]
        g = df[df.model == m].groupby("setting")[metric]
        mu = g.mean().reindex(settings).values
        se = (g.std() / np.sqrt(g.count())).reindex(settings).values
        ax.plot(xs, mu, color=col, marker=mk, ms=4.2, lw=2.0 if m == "TranSurv" else 1.1, label=m,
                zorder=3 if m == "TranSurv" else 2, mec="white", mew=0.5)
        ax.fill_between(xs, mu - 1.96 * se, mu + 1.96 * se, color=col, alpha=0.12, lw=0, zorder=1)


def fig_curves(sim):
    ns = [1000, 2000, 4000, 8000]
    lams = [0.02, 0.05, 0.1, 0.2, 0.4, 1.0, 2.5]
    n_set, c_set = [f"n-{n}" for n in ns], [f"cens-{c}" for c in lams]
    rates = [100 * censoring(s) for s in c_set]
    fig, axes = plt.subplots(2, 3, figsize=(5.5, 3.9), constrained_layout=True)
    for row, (sets, xs, xl) in enumerate([(n_set, ns, "training sample size $n$"), (c_set, rates, "censoring rate (%)")]):
        for col, (metric, title, models) in enumerate([("cindex", "C-index", MODELS), ("ibs", "IBS", MODELS),
                                                       ("J" if row == 0 else "Jpf", HR_ERROR, COX_TYPE)]):
            ax = axes[row, col]
            curve(ax, sim, sets, xs, metric, models)
            ax.set_xlabel(xl)
            if row == 0:
                ax.set_title(title)
            elif metric == "Jpf":
                ax.set_ylabel(r"per failure, $2\|\hat h-h_0\|_{\mathcal{R}}^2/F_1(\tau)$")
            if row == 0:
                ax.set_xscale("log")
                ax.set_xticks(ns, [f"{n:g}" for n in ns])
                ax.minorticks_off()
            if metric in ("J", "Jpf"):
                ax.set_yscale("log")
    top = sim[sim.setting.isin(n_set)].groupby(["model", "setting"])["ibs"].mean()
    if top.max() > 0.22:  # keep the IBS scale readable; label the off-scale mean
        m, s = top.idxmax()
        axes[0, 1].set_ylim(top[top < 0.22].min() - 0.01, 0.215)
        axes[0, 1].annotate(f"{m}, $n={s[2:]}$: {top.max():.2f}", (float(s[2:]), 0.215), xytext=(4, -9),
                            textcoords="offset points", fontsize=7, color="#52514e")
    ax, j0 = axes[0, 2], sim[(sim.model == "TranSurv") & (sim.setting == n_set[0])]["J"].mean()
    ref, = ax.plot(ns, j0 * ns[0] / np.array(ns), color="#8a8984", ls="--", lw=0.9, zorder=1)  # rate of Theorem 2
    ax.legend([ref], [r"$\propto n^{-1}$"], loc="lower left", handlelength=1.8)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=4, handlelength=1.8, columnspacing=1.2)
    fig.savefig(os.path.join(FIG, "sample_size_censoring.pdf"))
    plt.close(fig)


def fig_theory(enc, reg):
    """Left: well-specified bounded encoder design, log-HR error and centred generalization gap of the
    fitted encoder against n, with a 1/n reference (Theorem 2, Lemma 6). Middle/right: C-index and log-HR
    error of TranSurv along the penalty path; dotted lines mark the validation-selected penalty."""
    ns = np.array(ENC["n"])
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.1), constrained_layout=True)
    ax = axes[0]
    for metric, col, mk, lab in (("J", "#2a78d6", "o", r"$\|\hat h-h_0\|_{\mathcal{R}}^2$"),
                                 ("cgap", "#eb6834", "s", r"$G_n(\hat h)-G_n(h_0)$")):
        g = enc[enc.model == "TranSurv-enc"].groupby("setting")[metric]
        mu = g.mean().reindex([f"enc-{n}" for n in ns]).values
        se = (g.std() / np.sqrt(g.count())).reindex([f"enc-{n}" for n in ns]).values
        ax.plot(ns, mu, color=col, marker=mk, ms=4.2, lw=1.6, label=lab, mec="white", mew=0.5)
        ax.fill_between(ns, mu - 1.96 * se, mu + 1.96 * se, color=col, alpha=0.12, lw=0)
        if metric == "J":
            ax.plot(ns, mu[0] * ns[0] / ns, color="#8a8984", ls="--", lw=0.9, label=r"$\propto n^{-1}$")
    ax.set(xscale="log", yscale="log", xlabel="training sample size $n$")
    ax.set_xticks(ns[::2], [f"{n:g}" for n in ns[::2]])
    ax.minorticks_off()
    ax.legend(handlelength=1.6, fontsize=7)
    lam = [0.0, 1e-5, 1e-4, 1e-3, 1e-2]
    names, xs = [f"l2-{l:g}" for l in lam], [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    labels = {"risk-product": r"$h_0=x_1x_2$", "rho-0.5": r"$h_0=x_1x_{20}+x_6x_{16}$"}
    for ax, (metric, yl) in zip(axes[1:], [("cindex", "C-index"), ("J", HR_ERROR)]):
        for s, col, mk in [("risk-product", "#2a78d6", "o"), ("rho-0.5", "#eb6834", "s")]:
            g = reg[reg.setting == s].groupby("model")[metric].mean()
            ax.plot(xs, g.reindex(names).values, color=col, marker=mk, ms=4, lw=1.4, label=labels[s], mec="white", mew=0.5)
            ax.axhline(g["full-cohort"], color=col, ls=":", lw=0.9, alpha=0.8)
        ax.set(xscale="log", xlabel=r"penalty $\lambda$", ylabel=yl)
        ax.set_xticks(xs, ["0"] + [f"$10^{{{round(np.log10(l))}}}$" for l in xs[1:]])
        ax.minorticks_off()
        ax.legend(handlelength=2.0, fontsize=7)
    fig.savefig(os.path.join(FIG, "theory_checks.pdf"))
    plt.close(fig)


def fig_ranks(real):
    """Average rank of each method over the fifteen cohorts (lower is better), with the Nemenyi
    critical difference drawn from the best method."""
    sets = LOW_DIM + HIGH_DIM
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.0), constrained_layout=True)
    for ax, metric, title in zip(axes, ["cindex", "ibs"], ["C-index", "Integrated Brier score"]):
        r, p, _ = ranks(real, sets, metric)
        k, n = len(MODELS), len(sets)
        cd = 2.949 * np.sqrt(k * (k + 1) / (6 * n))  # Nemenyi, k = 7, alpha = 0.05
        order = r.sort_values(ascending=False)
        ys = np.arange(k)
        ax.axvspan(order.iloc[-1], order.iloc[-1] + cd, color="#e6e5e1", lw=0, zorder=0)
        for y, (m, v) in zip(ys, order.items()):
            col, mk = STYLE[m]
            ax.hlines(y, 1, v, color="#d6d5d0", lw=0.8, zorder=1)
            ax.plot(v, y, marker=mk, color=col, ms=6, mec="white", mew=0.6, zorder=3)
            ax.text(v + 0.12, y, f"{v:.2f}", va="center", fontsize=7.5, color="#52514e")
        ax.set_yticks(ys, list(order.index))
        ax.set(xlim=(1, k), xlabel=f"average rank over {n} cohorts")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        print(metric, "Friedman p =", f"{p:.2e}", "CD =", round(cd, 2))
    fig.savefig(os.path.join(FIG, "average_ranks.pdf"))
    plt.close(fig)


def ablation(sim):
    """Mean C-index and log-HR error of encoder/loss combinations over groups of simulated settings;
    the best value of each row is in bold."""
    groups = [("Products (7)", [f"risk-{r}" for r in ("product", "sign")] + [f"rho-{r}" for r in (0.1, 0.3, 0.5, 0.7, 0.9)]),
              ("Others (4)", [f"risk-{r}" for r in ("linear", "quadratic", "trig", "logexp")])]
    models = ["Cox-pairs", "DeepSurv", "DeepHit", "NoMix", "FT-DeepHit", "TranSurv-raw"]  # all without calibration
    out = []
    for lab, sets in groups:
        d = sim[sim.setting.isin(sets)].groupby(["setting", "model"])
        for metric, name in (("cindex", f"{lab} & C-index"), ("J", " & log hazard-ratio error")):
            v = d[metric].mean().unstack().reindex(columns=models).mean().round(3)
            best = v.max() if metric == "cindex" else v.min()
            cells = ["n/a" if np.isnan(v[m]) else rf"\textbf{{{v[m]:.3f}}}" if v[m] == best else f"{v[m]:.3f}" for m in models]
            out.append(f"{name} & " + " & ".join(cells) + r" \\")
    return "\n".join(out)


def regularization(reg):
    """C-index of TranSurv (d = 64) under alternative regularizers and risk-set constructions;
    the best value of each column is in bold."""
    tex = lambda l: "0" if l == 0 else f"10^{{{round(np.log10(l))}}}"
    rows = [("full-cohort", r"$\ell_2$, $\lambda$ selected (default)"),
            *[(f"l2-{l:g}", rf"$\ell_2$, $\lambda={tex(l)}$") for l in (0.0, 1e-5, 1e-4, 1e-3)],
            *[(f"l1-{l:g}", rf"$\ell_1$, $\lambda={tex(l)}$") for l in (1e-5, 1e-4)],
            ("dropout-0", r"no dropout, $\lambda=0$"), ("dropout-0.3", r"dropout 0.3, $\lambda=0$"),
            ("batch-64", r"mini-batches of 64"), ("batch-256", r"mini-batches of 256")]
    cols = ["risk-product", "rho-0.5", "metabric", "support"]
    m = reg.groupby(["model", "setting"])["cindex"].mean().round(3)
    best = {s: max(m.loc[(v, s)] for v, _ in rows) for s in cols}
    cell = lambda v, s: rf"\textbf{{{m.loc[(v, s)]:.3f}}}" if m.loc[(v, s)] == best[s] else f"{m.loc[(v, s)]:.3f}"
    out = [f"{lab} & " + " & ".join(cell(v, s) for s in cols) + r" \\" for v, lab in rows]
    out.insert(1, r"\midrule")
    out.insert(10, r"\midrule")
    return "\n".join(out)


def calibration(high, reps=2):
    """IBS of the default and extended searches before and after the calibration slope (same fits), and
    of DeepSurv, over the first cross-validation repetitions of the genomic cohorts: means over cohorts
    and paired differences with 95% intervals."""
    d = high[high.rep.apply(lambda r: r[0] < reps)]
    cell = lambda m: d[d.model == m].groupby("setting")["ibs"].mean().mean()
    ci = lambda a, b: "${:+.4f}$ & $[{:+.4f}, {:+.4f}]$".format(*paired(d, HIGH_DIM, "ibs", a, b))
    rows = [("TranSurv, default grid (8)", "TranSurv-raw", "TranSurv"),
            ("TranSurv, extended grid (72)", "TranSurv-HPO", "TranSurv-HPO+cal"),
            ("DeepSurv", "DeepSurv", "DeepSurv+cal")]
    return "\n".join(f"{lab} & {cell(a):.4f} & {cell(b):.4f} & {ci(b, a)} \\\\" for lab, a, b in rows)


def differences(real):
    """Mean over the fifteen cohorts of the paired difference TranSurv minus each competitor, with 95%
    intervals from the corrected resampled variance (quoted in Section 5.3)."""
    sets = LOW_DIM + HIGH_DIM
    return "\n".join(f"{metric} TranSurv - {m}: " + "{:+.4f} [{:+.4f}, {:+.4f}]".format(*paired(real, sets, metric, "TranSurv", m))
                     for metric in ("cindex", "ibs") for m in MODELS if m != "TranSurv")


def sensitivity(sens):
    """nwtco: IBS of TranSurv, RSF and DeepHit at three horizons with marginal Kaplan-Meier censoring
    weights and at the 90th percentile with censoring weights from a Cox model, with the paired difference
    TranSurv minus RSF and the number at risk at the horizon (mean over test folds)."""
    x, t, e = load_real("nwtco")
    from sklearn.model_selection import KFold
    folds = [te for r in range(10) for _, te in KFold(5, shuffle=True, random_state=r).split(x)]
    out = []
    for col, lab, q in [("ibs50", "50th, Kaplan-Meier", 0.5), ("ibs75", "75th, Kaplan-Meier", 0.75),
                        ("ibs", "90th, Kaplan-Meier", 0.9), ("ibs_cox", "90th, Cox model", 0.9)]:
        risk = np.mean([(t[f] >= np.quantile(t[f], q)).sum() for f in folds])
        cells = [sens[sens.model == m][col].mean() for m in ("TranSurv", "RSF", "DeepHit")]
        m, lo, hi = paired(sens, ["nwtco"], col, "TranSurv", "RSF")
        out.append(f"{lab} & {risk:.0f} & " + " & ".join(f"{c:.4f}" for c in cells) + f" & ${m:+.4f}$ & $[{lo:+.4f}, {hi:+.4f}]$ \\\\")
    return "\n".join(out)




LABEL = {"risk-linear": "$x_1+2x_2$", "risk-quadratic": "$-x_1^2-x_2^2$", "risk-product": "$x_1x_2$",
         "risk-trig": r"$\arctan x_1+\cos x_2$", "risk-logexp": r"$\log|x_1|+e^{x_2}$", "risk-sign": r"$\operatorname{sgn}(x_1x_2)$",
         **{f"rho-{r}": rf"$\rho={r}$" for r in (0.1, 0.3, 0.5, 0.7, 0.9)},
         "disc-linear": "$x_1+2x_2$", "disc-product": "$x_1x_2$", "disc-sign": r"$\operatorname{sgn}(x_1x_2)$"}
SIM_GROUPS = [("Proportional hazards, independent covariates", [f"risk-{r}" for r in ("linear", "quadratic", "product", "trig", "logexp", "sign")]),
              (r"Proportional hazards, $h_0=x_1x_{20}+x_6x_{16}$, correlated covariates", [f"rho-{r}" for r in (0.1, 0.3, 0.5, 0.7, 0.9)]),
              ("Discrete-time logistic hazard, log-odds", [f"disc-{r}" for r in ("linear", "product", "sign")])]


def grouped(df, groups, metric, cv, models=MODELS, labels=None, ncol=8):
    out = []
    for i, (head, sets) in enumerate(groups):
        if i:
            out.append(r"\midrule")
        out.append(rf"\multicolumn{{{ncol}}}{{l}}{{\textit{{{head}}}}}\\")
        labs = [labels(s) if labels else s for s in sets]
        out.append(table(df, sets, labs, metric, cv, models))
    return "\n".join(out)


if __name__ == "__main__":
    os.makedirs(TAB, exist_ok=True)
    sim, real, high, reg = (load(e) for e in ("sim", "real", "high", "reg"))
    real = pd.concat([real, high], ignore_index=True)
    simlab = lambda s: f"{LABEL[s]} ({100 * censoring(s):.0f}\\%)"
    reallab = lambda s: rf"\texttt{{{s}}}"
    for metric in ("cindex", "ibs"):
        save(f"sim_{metric}", grouped(sim, SIM_GROUPS, metric, cv=False, labels=simlab))
        body = grouped(real, [("Clinical cohorts", LOW_DIM), ("Genomic cohorts, fold-internal screening", HIGH_DIM)],
                       metric, cv=True, labels=reallab)
        r, p, _ = ranks(real, LOW_DIM + HIGH_DIM, metric)
        best = r.min()
        cells = [rf"\mathbf{{{r[m]:.2f}}}" if r[m] == best else f"{r[m]:.2f}" for m in MODELS]
        save(f"real_{metric}", body + "\n\\midrule\nAverage rank & " + " & ".join(f"${c}$" for c in cells) + r" \\" + f" % Friedman p = {p:.2e}")
    save("sim_J", grouped(sim, SIM_GROUPS[:2], "J", cv=False, models=COX_TYPE, labels=simlab, ncol=5))
    save("ablation", ablation(load("sim", tags=("lbfgs",))))
    save("regularization", regularization(reg))
    save("calibration", calibration(high))
    save("sensitivity", sensitivity(load("sens")))
    save("differences", differences(real))
    fig_curves(sim)
    fig_theory(load("enc"), reg)
    fig_ranks(real)
    print({k: len(v) for k, v in dict(sim=sim, real=real, reg=reg).items()})
