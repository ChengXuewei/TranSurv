"""Survival losses, training loops, survival curves and evaluation metrics."""

import numpy as np
import pandas as pd
import scipy.integrate
import torch
import torch.nn.functional as F
from pycox.evaluation import EvalSurv
from scipy.optimize import minimize, minimize_scalar

scipy.integrate.simps = lambda y, x: scipy.integrate.simpson(y, x=x)  # pycox 0.3 calls the removed simps
from pycox.models.data import pair_rank_mat
from pycox.models.loss import nll_pc_hazard_loss, nll_pmf, rank_loss_deephit_single


# ----------------------------------------------------------------------------- Cox
def tie_last(y):
    """Sort times in decreasing order; return the order and, per position, the last index of its tie group."""
    order = np.argsort(-y, kind="stable")
    ys = y[order]
    return order, np.searchsorted(-ys, -ys, side="right") - 1


def cox_nll(h, t, e):
    """Negative log partial likelihood (Breslow ties) of the given cohort, divided by its size.
    Sorting by time turns every risk-set sum into a cumulative sum."""
    order = torch.argsort(t, descending=True, stable=True)
    ts, hs = t[order], h.view(-1)[order]
    last = torch.searchsorted(-ts, -ts, right=True) - 1
    return ((torch.logcumsumexp(hs, 0)[last] - hs) * e[order]).sum() / len(t)


def cox_objective(b, x, t, e, lam):
    """Per-subject negative log partial likelihood (Breslow ties) of x @ b plus lam * |b|^2, and its gradient."""
    order, last = tie_last(t)
    xs, es = x[order].astype(float), e[order]
    h = xs @ b
    w = np.exp(h - h.max())
    s0 = np.cumsum(w)[last]
    s1 = np.cumsum(w[:, None] * xs, axis=0)[last]
    n = len(t)
    f = ((np.log(s0) + h.max() - h) * es).sum() / n + lam * b @ b
    g = ((s1 / s0[:, None] - xs) * es[:, None]).sum(0) / n + 2 * lam * b
    return f, g


def fit_linear(x, t, e, lam):
    """Penalized linear Cox fit, minimized by L-BFGS to a gradient below 1e-9."""
    out = minimize(cox_objective, np.zeros(x.shape[1]), args=(x, t, e, lam), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=20000, maxfun=40000, gtol=1e-9, ftol=1e-15))
    return out.x


def breslow(h, y, e):
    """Breslow cumulative baseline hazard at the distinct failure times (scores shifted by max h)."""
    c = h.max()
    o = np.argsort(y)
    at_risk = np.cumsum(np.exp(h[o] - c)[::-1])[::-1]
    t, d = np.unique(y[e == 1], return_counts=True)
    return t, np.cumsum(d / at_risk[np.searchsorted(y[o], t)]), c


def calibrate(groups, upper=1.0):
    """Shrinkage factor gamma in [0, upper] maximizing the summed partial likelihood of gamma * h
    over held-out groups (h, t, e), each with its own risk sets (cross-validated calibration slope)."""
    def nll(g):
        out = 0.0
        for h, t, e in groups:
            order, last = tie_last(t)
            out += ((np.logaddexp.accumulate(g * h[order])[last] - g * h[order]) * e[order]).sum()
        return out
    return minimize_scalar(nll, bounds=(0.0, upper), method="bounded").x


def cox_surv(h, base):
    t, H, c = base
    s = np.exp(-np.outer(H, np.exp(h - c)))
    return pd.DataFrame(np.vstack([np.ones(len(h)), s]), index=np.r_[0.0, t])


# ------------------------------------------------------------------- discrete time
def deephit_loss(phi, idx, ev, alpha=0.2, sigma=0.1):
    rank = torch.as_tensor(pair_rank_mat(idx.cpu().numpy(), ev.cpu().numpy()), device=phi.device)
    return alpha * nll_pmf(phi, idx, ev) + (1 - alpha) * rank_loss_deephit_single(phi, idx, ev, rank, sigma)


def deephit_surv(phi, cuts, sub=10):
    """Survival from the DeepHit PMF, linearly interpolated within intervals (constant density, as pycox)."""
    pmf = F.softmax(F.pad(phi, (0, 1)), 1)[:, :-1]
    s = (1 - pmf.cumsum(1)).T.cpu().numpy()
    w = np.linspace(0, 1, sub + 1)[:-1]
    grid = np.r_[(cuts[:-1, None] + w * np.diff(cuts)[:, None]).ravel(), cuts[-1]]
    surv = np.vstack([(s[:-1, None] + w[:, None] * (s[1:] - s[:-1])[:, None]).reshape(-1, s.shape[1]), s[-1:]])
    return pd.DataFrame(surv, index=grid)


def pc_labels(y, e, cuts):
    """Interval index, event indicator and elapsed fraction for the piecewise-constant hazard."""
    k = np.clip(np.searchsorted(cuts, y) - 1, 0, len(cuts) - 2)
    frac = np.clip((y - cuts[k]) / np.diff(cuts)[k], 0, 1)
    return k, e * (y <= cuts[-1]), frac


def pc_loss(phi, k, ev, frac):
    return nll_pc_hazard_loss(phi, k, ev, frac)


def pc_surv(phi, cuts, sub=10):
    haz = F.softplus(phi).repeat_interleave(sub, 1) / sub
    s = torch.exp(-torch.cumsum(F.pad(haz, (1, 0)), 1))
    grid = np.r_[cuts[0], np.concatenate([np.linspace(a, b, sub + 1)[1:] for a, b in zip(cuts[:-1], cuts[1:])])]
    return pd.DataFrame(s.T.cpu().numpy(), index=grid)


# ------------------------------------------------------------------------ training
def penalty(net, kind):
    return sum((p.abs() if kind == "l1" else p.pow(2)).sum() for p in net.parameters())


def _snapshot(net):
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def train_full(net, fit_loss, val_loss, lam=0.0, reg="l2", lr=1e-3, steps=2000, patience=100):
    """Full-cohort Adam steps on the penalized loss, early-stopped on the validation loss."""
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    best, state, wait, net.best_step = np.inf, _snapshot(net), 0, 0
    for step in range(steps):
        net.train()
        opt.zero_grad()
        (fit_loss() + lam * penalty(net, reg)).backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            v = val_loss().item()
        if v < best - 1e-6:
            best, state, wait, net.best_step = v, _snapshot(net), 0, step + 1
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(state)
    net.eval()
    return best


def train_steps(net, fit_loss, lam, steps):
    """A fixed number of full-cohort Adam steps on the penalized loss (no validation)."""
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    net.train()
    for _ in range(steps):
        opt.zero_grad()
        (fit_loss() + lam * penalty(net, "l2")).backward()
        opt.step()
    net.eval()


def train_batches(net, loss, fit, val, lam=0.0, reg="l2", lr=1e-3, batch=256, epochs=200, patience=10):
    """Mini-batch Adam on the penalized loss, early-stopped on the validation loss (discrete-time models)."""
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n, best, state, wait = len(fit[0]), np.inf, _snapshot(net), 0
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(n, device=fit[0].device).split(batch):
            if len(b) > 1:
                opt.zero_grad()
                (loss(net(fit[0][b]), *[a[b] for a in fit[1:]]) + lam * penalty(net, reg)).backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            v = loss(net(val[0]), *val[1:]).item()
        if v < best - 1e-6:
            best, state, wait = v, _snapshot(net), 0
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(state)
    net.eval()
    return best


# ------------------------------------------------------------------------- metrics
def concordance(pred, y, e, chunk=500):
    """Concordance over pairs with y_i < y_j and a failure at y_i, or y_i = y_j with j censored: the proportion
    in which subject i is predicted to be at higher risk, with ties counting one half. `pred` holds either the
    log-risk scores of a proportional hazards model (Harrell's C) or survival curves (DataFrame, times x
    subjects) compared at the failure time y_i (time-dependent concordance of Antolini et al., 2005)."""
    if isinstance(pred, pd.DataFrame):
        idx = np.clip(np.searchsorted(pred.index.values, y, side="right") - 1, 0, len(pred) - 1)
        surv = pred.values
    else:
        idx, surv = np.zeros(len(y), dtype=int), -np.asarray(pred, dtype=float)[None, :]
    num = den = 0.0
    for ev in np.array_split(np.flatnonzero(e == 1), max(1, int(e.sum()) // chunk)):
        s = surv[idx[ev]]  # predicted survival of every subject j (columns) at the failure time of i (rows)
        own = s[np.arange(len(ev)), ev][:, None]
        comp = (y > y[ev, None]) | ((y == y[ev, None]) & (e == 0))
        num += ((own < s) + 0.5 * (own == s))[comp].sum()
        den += comp.sum()
    return num / den


def evaluate(surv, y, e, score=None):
    """C-index (Harrell's C of the score for proportional hazards models, time-dependent C otherwise) and the
    KM-weighted integrated Brier score on [min y, 90% quantile of y]."""
    return concordance(surv if score is None else score, y, e), ibs(surv, y, e)


def ibs(surv, y, e, q=0.9, censor="km"):
    """Integrated Brier score on [min y, q-quantile of y], with Kaplan-Meier censoring weights or with
    subject-specific censoring curves (a DataFrame with one column per subject)."""
    grid = np.linspace(y.min(), np.quantile(y, q), 100)
    return EvalSurv(surv, y, e, censor_surv=censor).integrated_brier_score(grid)


def cox_risk(h, y, e):
    """Normalized Cox risk P_n[Delta {log S_{n,h}(Y) - h(X)}] of Section 4."""
    order, last = tie_last(y)
    hs = h[order]
    log_s = np.logaddexp.accumulate(hs)[last] - np.log(len(y))
    return ((log_s - hs) * e[order]).sum() / len(y)


def hr_error(h, h0, y, e):
    """J(h - h0): failure-averaged variance of h - h0 within risk sets weighted by exp(h0)."""
    order, last = tie_last(y)
    w = np.exp(h0[order] - h0.max())
    v = (h - h0)[order]
    v = v - v.mean()
    s0, s1, s2 = (np.cumsum(w * v**k)[last] for k in range(3))
    return ((s2 / s0 - (s1 / s0) ** 2) * e[order]).sum() / len(y)
