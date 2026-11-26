"""Experiments of the paper.

    python run.py sim real high reg   # simulations, clinical and genomic cohorts, regularization study
    python run.py enc map sens        # well-specified encoder design, interaction maps, nwtco sensitivity

A task is one simulated replicate or one cross-validation fold. It fits every model on the
training fold (80% fitting, 20% validation for early stopping and configuration selection),
scores the held-out subjects and writes results/<experiment>/<task>.json. TranSurv and DeepSurv
are recorded twice from the same fit, before and after the cross-validated calibration slope.
Parallel workers claim tasks through lock files; delete results/*/*.lock before restarting an
interrupted run.
"""

import argparse
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from pycox.preprocessing.label_transforms import LabTransDiscreteTime
from sklearn.model_selection import KFold
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from torch import nn

import survival as sv
from baselines import CoFormerSurv, NoMix, SurvTRACE, mlp
from data import LOW_DIM, csis, load_real, simulate
from transurv import TranSurv

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HERE = os.path.dirname(os.path.abspath(__file__))
HIGH_DIM = ["Transbig", "vdx", "DBCD", "vdv", "GSE13507", "GSE9891", "TCGAmirna", "TCGA", "AML", "DLBCL"]

LAMS = (0.0, 1e-5, 1e-4, 1e-3)  # quadratic-penalty grid shared by all networks
GRID = {
    "Cox": [dict(lam=l) for l in (0.0, 1e-3, 1e-2, 1e-1)],
    "Cox-pairs": [dict(lam=l) for l in (1e-4, 1e-3, 1e-2, 1e-1)],
    "TranSurv-enc": [dict(d=8, lam=l, steps=5000) for l in LAMS],  # the architecture of the true encoder
    "DeepSurv": [dict(width=w, lam=l) for w in (32, 128) for l in LAMS],
    "DeepHit": [dict(width=w, lr=r, lam=l) for w in (32, 128) for r in (1e-3, 1e-2) for l in LAMS],
    "SurvTRACE": [dict(hidden=h, lam=l) for h in (16, 32) for l in LAMS],
    "CoFormerSurv": [dict(hidden=h, lam=l) for h in (50, 100) for l in LAMS],
    **{m: [dict(d=d, lam=l) for d in (32, 64) for l in LAMS] for m in ("TranSurv", "NoMix")},
    "FT-DeepHit": [dict(d=d, lr=r, lam=l) for d in (32, 64) for r in (1e-3, 1e-2) for l in LAMS],
    "TranSurv-HPO": [dict(d=d, heads=h, lam=l, dropout=q) for d in (16, 32, 64) for h in (1, 2, 4)
                     for l in (0.0, 1e-4, 1e-3, 1e-2) for q in (0.1, 0.3)],  # extended search
}
MAIN = ["Cox", "RSF", "DeepSurv", "DeepHit", "SurvTRACE", "CoFormerSurv", "TranSurv"]
ABLATION = ["NoMix", "FT-DeepHit", "Cox-pairs"]
CAL = {"TranSurv": ("TranSurv-raw", "TranSurv"), "DeepSurv": ("DeepSurv", "DeepSurv+cal"),
       "TranSurv-HPO": ("TranSurv-HPO", "TranSurv-HPO+cal")}  # rows before and after the calibration slope

SIM = {
    **{f"risk-{r}": dict(risk=r) for r in ("linear", "quadratic", "product", "trig", "logexp", "sign")},
    **{f"n-{n}": dict(risk="product", n=n) for n in (1000, 2000, 4000, 8000)},
    **{f"cens-{c}": dict(risk="product", lam_c=c) for c in (0.02, 0.05, 0.1, 0.2, 0.4, 1.0, 2.5)},
    **{f"rho-{r}": dict(risk="distant", rho=r) for r in (0.1, 0.3, 0.5, 0.7, 0.9)},
    **{f"disc-{r}": dict(model="discrete", risk=r) for r in ("linear", "product", "sign")},
    "add-0.5": dict(risk="additive4", rho=0.5),  # null design for the interaction maps of rho-0.5
}
ENC = dict(m=5, d=8, tau=2.0, lam_c=0.2, n=(500, 1000, 2000, 4000, 8000, 16000))
MAPS = ("risk-product", "rho-0.5", "risk-linear", "add-0.5")
REG_VARIANTS = {  # TranSurv (d = 64) under alternative regularization and risk-set constructions
    **{f"l2-{l:g}": [dict(d=64, lam=l)] for l in (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)},
    **{f"l1-{l:g}": [dict(d=64, lam=l, reg="l1")] for l in (1e-5, 1e-4, 1e-3)},
    **{f"dropout-{p:g}": [dict(d=64, lam=0.0, dropout=p)] for p in (0.0, 0.3)},
    "full-cohort": [dict(d=64, lam=l) for l in LAMS],
    **{f"batch-{b}": [dict(d=64, lam=l, batch=b) for l in LAMS] for b in (64, 256)},
}


def tensor(a, dtype=torch.float32):
    return torch.as_tensor(np.asarray(a), dtype=dtype, device=DEV)


def build(name, p, cfg, n_out=1):
    if name == "Cox":
        return nn.Linear(p, 1, bias=False)
    if name in ("DeepSurv", "DeepHit"):
        return mlp(p, n_out, cfg["width"])
    if name == "SurvTRACE":
        return SurvTRACE(p, n_out, cfg["hidden"])
    if name == "CoFormerSurv":
        return CoFormerSurv(p, cfg["hidden"])
    if name == "NoMix":
        return NoMix(p, cfg["d"], dim_feedforward=2 * cfg["d"], dropout=cfg.get("dropout", 0.1), out_features=n_out)
    return TranSurv(p, cfg["d"], nhead=cfg.get("heads", 2), dim_feedforward=2 * cfg["d"],
                    dropout=cfg.get("dropout", 0.1), out_features=n_out)


# ------------------------------------------------------------------------- model families
def fit_cox(name, cfg, D):
    """Cox-type score: full-cohort penalized partial likelihood (or mini-batch risk sets if cfg['batch'])."""
    net = build(name, D["p"], cfg).to(DEV)
    xf, xv, xt = tensor(D["xf"]), tensor(D["xv"]), tensor(D["xt"])
    tf, tv = tensor(D["tf"], torch.float64), tensor(D["tv"], torch.float64)
    ef, ev = tensor(D["ef"]), tensor(D["ev"])
    lam, reg = cfg["lam"], cfg.get("reg", "l2")
    if name == "CoFormerSurv":  # transductive: one pass over fitting, validation and test subjects
        xa, i, j = torch.cat([xf, xv, xt]), len(xf), len(xf) + len(xv)
        net.set_graph(xa)
        val = sv.train_full(net, lambda: sv.cox_nll(net(xa)[:i], tf, ef),
                            lambda: sv.cox_nll(net(xa)[i:j], tv, ev), lam, reg)
        with torch.no_grad():
            h = net(xa).view(-1)
        hf, hv, ht = h[:i], h[i:j], h[j:]
    else:
        if "batch" in cfg:
            val = sv.train_batches(net, sv.cox_nll, (xf, tf, ef), (xv, tv, ev), lam, reg, batch=cfg["batch"], patience=20)
        else:
            val = sv.train_full(net, lambda: sv.cox_nll(net(xf), tf, ef), lambda: sv.cox_nll(net(xv), tv, ev), lam, reg,
                                steps=cfg.get("steps", 2000))
        with torch.no_grad():
            hf, hv, ht = (net(x).view(-1) for x in (xf, xv, xt))
    hf, hv, ht = (a.double().cpu().numpy() for a in (hf, hv, ht))
    base = sv.breslow(np.r_[hf, hv], D["t_tr"], D["e_tr"])
    return val, sv.cox_surv(ht, base), dict(net=net, ht=ht, hf=hf, hv=hv)


def pairs(x):
    """Covariates followed by all pairwise products."""
    i, j = np.triu_indices(x.shape[1], 1)
    return np.hstack([x, x[:, i] * x[:, j]])


def fit_linear(name, cfg, D):
    """Linear Cox model (with all pairwise products for Cox-pairs): penalized partial likelihood
    minimized to convergence by L-BFGS."""
    feats = (lambda x: pairs(x).astype(float)) if name == "Cox-pairs" else (lambda x: x.astype(float))
    xf, xv, xt = (feats(D[k]) for k in ("xf", "xv", "xt"))
    b = sv.fit_linear(xf, D["tf"], D["ef"], cfg["lam"])
    hf, hv, ht = xf @ b, xv @ b, xt @ b
    val = sv.cox_objective(b, xv, D["tv"], D["ev"], 0.0)[0]
    base = sv.breslow(np.r_[hf, hv], D["t_tr"], D["e_tr"])
    return val, sv.cox_surv(ht, base), dict(score=lambda x: feats(x) @ b, ht=ht, hf=hf, hv=hv)


def fit_deephit(name, cfg, D):
    """Discrete-time PMF with the DeepHit loss on 100 cuts at quantiles of the Kaplan-Meier estimate of the
    training times (Kvamme and Borgan, 2021), or on the observed support when it has at most 100 values."""
    t, e = D["t_tr"], D["e_tr"]
    support = np.unique(t)
    lab = (LabTransDiscreteTime(np.r_[0.0, support]) if len(support) <= 100
           else LabTransDiscreteTime(100, scheme="quantiles").fit(t, e))
    cuts = lab.cuts
    pack = lambda x, t, e: (tensor(x),) + tuple(tensor(a, d) for a, d in zip(lab.transform(t, e), (torch.long, torch.float32)))
    net = build(name, D["p"], cfg, len(cuts)).to(DEV)
    val = sv.train_batches(net, sv.deephit_loss, pack(D["xf"], D["tf"], D["ef"]), pack(D["xv"], D["tv"], D["ev"]),
                           cfg["lam"], lr=cfg["lr"], batch=256, epochs=200, patience=10)
    with torch.no_grad():
        return val, sv.deephit_surv(net(tensor(D["xt"])), cuts), {}


def fit_pchazard(name, cfg, D):
    """SurvTRACE: piecewise-constant hazards on the event-time quartiles, its default training schedule."""
    t, e = D["t_tr"], D["e_tr"]
    cuts = np.unique(np.r_[0.0, np.quantile(t[e == 1], [0.25, 0.5, 0.75]), t.max()])
    pack = lambda x, t, e: (tensor(x),) + tuple(tensor(a, d) for a, d in zip(sv.pc_labels(t, e, cuts), (torch.long, torch.float32, torch.float32)))
    net = build(name, D["p"], cfg, len(cuts) - 1).to(DEV)
    val = sv.train_batches(net, sv.pc_loss, pack(D["xf"], D["tf"], D["ef"]), pack(D["xv"], D["tv"], D["ev"]),
                           cfg["lam"], batch=64, epochs=100, patience=5)
    with torch.no_grad():
        return val, sv.pc_surv(net(tensor(D["xt"])), cuts), {}


def fit_rsf(D):
    rsf = RandomSurvivalForest(n_estimators=100, min_samples_split=10, min_samples_leaf=15,
                               max_features="sqrt", n_jobs=1, random_state=D["seed"])
    x = np.vstack([D["xf"], D["xv"]])
    rsf.fit(x, Surv.from_arrays(D["e_tr"].astype(bool), D["t_tr"]))
    return np.nan, pd.DataFrame(rsf.predict_survival_function(D["xt"], return_array=True).T, index=rsf.unique_times_), {}


def calibrated(name, best, D, k=5):
    """Shrink the selected Cox-type score by a cross-validated calibration slope: refit the selected
    configuration on k folds of the training fold for the same number of steps (repeating the screening
    step inside every fold), and choose the factor in [0, 1] that maximizes the partial likelihood of
    the held-out scores."""
    val, _, extra, cfg = best
    x, t, e = D["x_raw"], D["t_tr"], D["e_tr"]
    groups = []
    for i, (a, b) in enumerate(KFold(k, shuffle=True, random_state=D["seed"]).split(x)):
        z = prep(x[a], t[a], e[a], screen=True) if D["screen"] else D["z"]
        torch.manual_seed(D["seed"] + i)
        net = build(name, z(x[:1]).shape[1], cfg).to(DEV)
        xa, ta, ea = tensor(z(x[a])), tensor(t[a], torch.float64), tensor(e[a])
        sv.train_steps(net, lambda: sv.cox_nll(net(xa), ta, ea), cfg["lam"], max(extra["net"].best_step, 1))
        with torch.no_grad():
            groups.append((net(tensor(z(x[b]))).view(-1).double().cpu().numpy(), t[b], e[b]))
    g = sv.calibrate(groups)
    base = sv.breslow(g * np.r_[extra["hf"], extra["hv"]], t, e)
    extra = dict(extra, ht=g * extra["ht"], hf=g * extra["hf"], gamma=g)
    return val, sv.cox_surv(extra["ht"], base), extra, dict(cfg, gamma=round(float(g), 4))


def fit(name, D, grid=None):
    """Fit every configuration of a model; keep the one with the smallest validation loss."""
    if name == "RSF":
        return fit_rsf(D) + ({},)
    family = (fit_linear if name.startswith("Cox") else fit_deephit if name.endswith("DeepHit")
              else fit_pchazard if name == "SurvTRACE" else fit_cox)
    best = None
    for cfg in grid or GRID[name]:
        torch.manual_seed(D["seed"])
        out = family("TranSurv" if name in REG_VARIANTS else name, cfg, D)
        if best is None or out[0] < best[0]:
            best = out + (cfg,)
    return best


# --------------------------------------------------------------------------------- tasks
def prep(x, t, e, screen=False):
    """Covariate map learned from training data only: concordance screening to n / log(n) features
    (genomic cohorts) and standardization with training moments."""
    cols = csis(x, t, e, int(len(t) / np.log(len(t)))) if screen else slice(None)
    mu, sd = x[:, cols].mean(0), x[:, cols].std(0) + 1e-8
    return lambda a: ((a[:, cols] - mu) / sd).astype("float32")


def split(x, t, e, xt, tt, et, seed, screen=False):
    """80/20 fitting/validation split of the training fold. The covariate map is learned on the training
    fold, and on its fitting part when it includes outcome-based screening."""
    idx = np.random.default_rng(seed).permutation(len(t))
    v, f = idx[: len(t) // 5], idx[len(t) // 5:]
    z = prep(x[f], t[f], e[f], screen=True) if screen else prep(x, t, e)
    o = np.r_[f, v]
    return dict(xf=z(x[f]), tf=t[f], ef=e[f], xv=z(x[v]), tv=t[v], ev=e[v], xt=z(xt), tt=tt, et=et, f=f,
                t_tr=t[o], e_tr=e[o], x_raw=x[o], p=z(x[:1]).shape[1], screen=screen, seed=seed, z=z)


def with_truth(D, h, ht, pop, hp, tau):
    """Attach the true log-risk: test scores, population cohort, horizon and failure mass F_1(tau)."""
    xp, tp, ep = pop
    D.update(h0t=ht, h0f=h[D["f"]], h0p=hp, tau=tau, pop=(D["z"](xp), tp, ep), F1=np.mean(ep * (tp <= tau)))
    return D


def sim_task(setting, rep):
    kw = dict(SIM[setting])
    n = kw.pop("n", 2000)
    x, t, e, h = simulate(n, rep, **kw)
    xt, tt, et, ht = simulate(2000, 10**6 + rep, **kw)
    D = split(x, t, e, xt, tt, et, rep)
    if kw.get("model", "ph") == "ph":  # true log-risk available: log hazard-ratio error and risk gap
        xp, tp, ep, hp = simulate(20000, 2 * 10**6 + rep, **kw)
        with_truth(D, h, ht, (xp, tp, ep), hp, np.quantile(tp, 0.9))
    return D


def encoder_truth():
    """True log-risk of the well-specified design: a fixed one-block encoder with m = 5 tokens of width 8,
    two heads, N(0, 1) token slopes and a readout scaled to unit standard deviation."""
    torch.manual_seed(2026)
    net = TranSurv(ENC["m"], ENC["d"], nhead=2, dim_feedforward=2 * ENC["d"]).eval()
    with torch.no_grad():
        net.feature_weight.normal_()
        net.readout.weight /= net(torch.randn(100000, ENC["m"])).std()
    return net


def enc_task(n, rep):
    """Bounded truth inside the encoder class, independent censoring and administrative censoring at the
    horizon tau, fixed before sampling, so that every failure lies in [0, tau]."""
    truth = encoder_truth()

    def draw(size, seed):
        r = np.random.default_rng(seed)
        x = r.standard_normal((size, ENC["m"])).astype("float32")
        with torch.no_grad():
            h = truth(torch.as_tensor(x)).view(-1).double().numpy()
        t = r.exponential(1.0, size) * np.exp(-h)
        c = np.minimum(r.exponential(1 / ENC["lam_c"], size), ENC["tau"])
        return x, np.minimum(t, c), (t <= c).astype(int), h

    x, t, e, h = draw(n, rep)
    xt, tt, et, ht = draw(5000, 10**6 + rep)
    xp, tp, ep, hp = draw(20000, 2 * 10**6 + rep)
    return with_truth(split(x, t, e, xt, tt, et, rep), h, ht, (xp, tp, ep), hp, ENC["tau"])


def real_task(name, rep, fold, screen):
    x, t, e = load_real(name)
    tr, te = list(KFold(5, shuffle=True, random_state=rep).split(x))[fold]
    D = split(x[tr], t[tr], e[tr], x[te], t[te], e[te], 1000 * rep + fold, screen)
    xa = np.vstack([D["xf"], D["xv"]]).astype(float)  # Cox model of the censoring time, for conditional IPCW
    b = sv.fit_linear(xa, D["t_tr"], 1 - D["e_tr"], 1e-2)
    D["censor"] = sv.cox_surv(D["xt"].astype(float) @ b, sv.breslow(xa @ b, D["t_tr"], 1 - D["e_tr"]))
    return D


def tasks(exp):
    if exp == "sim":
        return [(s, r) for r in range(20) for s in SIM]
    if exp in ("real", "high"):
        names = LOW_DIM if exp == "real" else HIGH_DIM
        return [(d, r, f) for r in range(10) for f in range(5) for d in names]
    if exp == "reg":
        return [(s, r) for r in range(20) for s in ("risk-product", "rho-0.5")] + \
               [(d, r, f) for r in range(5) for f in range(5) for d in ("metabric", "support")]
    if exp == "enc":
        return [(f"enc-{n}", r) for r in range(20) for n in ENC["n"]]
    if exp == "map":
        return [(s, r) for r in range(20) for s in MAPS]
    if exp == "sens":
        return [("nwtco", r, f) for r in range(10) for f in range(5)]
    raise ValueError(exp)


def run(exp, task, only=None):
    if exp == "enc":
        D, models = enc_task(int(task[0][4:]), task[1]), ["TranSurv-enc"]
    elif exp in ("sim", "map") or (exp == "reg" and len(task) == 2):
        D = sim_task(*task)
        models = MAIN + ABLATION if task[0].startswith(("risk-", "rho-")) else MAIN
        if exp == "map":
            D["map"], models = True, ["TranSurv"]
    else:
        D, models = real_task(*task, screen=exp == "high"), MAIN
    if exp == "reg":
        models = list(REG_VARIANTS)
    rows = []
    for name in list(only) if only else models:
        start = time.time()
        out = fit(name, D, REG_VARIANTS.get(name))
        if name in CAL and not D.get("map"):  # the same selected fit before and after calibration
            raw, cal = CAL[name]
            rows += [record(raw, out, D, start), record(cal, calibrated(name, out, D), D, start)]
        else:
            rows.append(record(CAL[name][0] if name in CAL else name, out, D, start))
    return rows


def record(name, out, D, start):
    """Test metrics of one fitted model. With a known log-risk: log-HR error, failure mass F_1(tau) and
    the training and population risks of the fitted and of the true score. For the cohorts: the IBS at
    shorter horizons and with covariate-dependent censoring weights."""
    val, surv, extra, cfg = out
    c, ibs = sv.evaluate(surv, D["tt"], D["et"], extra.get("ht"))  # proportional hazards models: score
    row = dict(model=name, cindex=c, ibs=ibs, val=val, cfg=cfg, secs=time.time() - start)
    if "censor" in D:
        row.update(ibs50=sv.ibs(surv, D["tt"], D["et"], q=0.5), ibs75=sv.ibs(surv, D["tt"], D["et"], q=0.75),
                   ibs_cox=sv.ibs(surv, D["tt"], D["et"], censor=D["censor"]))
    if "ht" in extra and "h0t" in D:
        tau, (xp, tp, ep) = D["tau"], D["pop"]
        risk = lambda h, t, e: sv.cox_risk(h, t, e * (t <= tau))
        row.update(J=sv.hr_error(extra["ht"], D["h0t"], D["tt"], D["et"] * (D["tt"] <= tau)), F1=D["F1"],
                   risk_fit0=risk(D["h0f"], D["tf"], D["ef"]), risk_pop0=risk(D["h0p"], tp, ep))
        if name != "CoFormerSurv":
            score = extra.get("score") or (lambda x: extra["net"](tensor(x)).view(-1).double().cpu().numpy())
            with torch.no_grad():
                hp = extra.get("gamma", 1.0) * score(xp)
            row.update(risk_fit=risk(extra["hf"], D["tf"], D["ef"]), risk_pop=risk(hp, tp, ep))
    if D.get("map") and "net" in extra:
        row["map"] = np.round(extra["net"].interaction_map(), 4).tolist()
    return row


def cost(exp, task):
    """Rough relative cost, used to start the longest tasks first."""
    if exp == "enc":
        return int(task[0][4:])
    if exp in ("real", "high", "sens"):
        return 10 * {"flchain": 6524, "gbsg": 2232, "metabric": 1904, "nwtco": 4028, "support": 8873}.get(task[0], 300)
    n = SIM.get(task[0], {}).get("n", 2000)
    return n * (2 if exp == "reg" else 10 if task[0].startswith(("risk-", "rho-")) else 7)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", nargs="+", choices=["sim", "real", "high", "reg", "enc", "map", "sens"])
    ap.add_argument("--models", nargs="*", help="rerun only these models")
    ap.add_argument("--tag", default="", help="suffix of the result files of a partial rerun")
    ap.add_argument("--shortest-first", action="store_true", help="process the queue from the cheapest task")
    ap.add_argument("--reps", type=int, help="only the first repetitions (replicates or cross-validation runs)")
    ap.add_argument("--only", nargs="*", help="only these settings or cohorts")
    ap.add_argument("--skip", nargs="*", default=[], help="skip these settings or cohorts (e.g. on workers with less memory)")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
    suffix = f".{args.tag}" if args.tag else ""
    queue = sorted(((e, t) for e in args.exp for t in tasks(e) if (args.reps is None or t[1] < args.reps)
                    and (args.only is None or t[0] in args.only) and t[0] not in args.skip), key=lambda q: -cost(*q))
    queue = queue[::-1] if args.shortest_first else queue
    for exp, task in queue:  # workers claim tasks through lock files
        path = os.path.join(HERE, "results", exp, "_".join(map(str, task)) + suffix + ".json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            os.close(os.open(path + ".lock", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        if not os.path.exists(path):
            rows = run(exp, task, args.models)
            with open(path + ".tmp", "w") as fh:
                json.dump([dict(r, task=list(task)) for r in rows], fh, default=float)
            os.replace(path + ".tmp", path)
            print(time.strftime("%H:%M:%S"), exp, task, " ".join(f"{r['model']}:{r['cindex']:.3f}" for r in rows), flush=True)
