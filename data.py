"""Simulated cohorts, real datasets and fold-internal concordance screening."""

import os

import numpy as np
import pandas as pd
from scipy.special import expit

RISKS = {
    "linear": lambda x: x[:, 0] + 2 * x[:, 1],
    "quadratic": lambda x: -x[:, 0] ** 2 - x[:, 1] ** 2,
    "product": lambda x: x[:, 0] * x[:, 1],
    "trig": lambda x: np.arctan(x[:, 0]) + np.cos(x[:, 1]),
    "logexp": lambda x: np.log(np.abs(x[:, 0])) + np.exp(x[:, 1]),
    "sign": lambda x: np.sign(x[:, 0] * x[:, 1]),
    "distant": lambda x: x[:, 0] * x[:, 19] + x[:, 5] * x[:, 15],
    "additive4": lambda x: x[:, 0] + x[:, 19] + x[:, 5] + x[:, 15],  # same covariates, no interaction
}

def simulate(n, seed, risk="product", model="ph", rho=0.0, lam_c=0.1, K=10, p=20):
    """Covariates X ~ N(0, Sigma), Sigma_jk = rho^|j-k|; independent censoring C ~ Exp(lam_c).

    ph:       hazard exp{h(x)} (unit baseline);
    discrete: P(T = k | T >= k, x) = expit(alpha_k + h(x)) on k = 1..K, censoring ceil(C) and K.
    Returns X, observed time, event indicator and the true log-risk h.
    """
    r = np.random.default_rng(seed)
    x = r.standard_normal((n, p))
    if rho:
        x = x @ np.linalg.cholesky(rho ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))).T
    c = r.exponential(1 / lam_c, n)
    if model == "discrete":
        h = RISKS[risk](x)
        hit = r.random((n, K)) < expit(np.linspace(-3, -1, K) + h[:, None])
        t = np.where(hit.any(1), hit.argmax(1) + 1, K + 1)
        c = np.minimum(np.ceil(c), K)
    else:
        h = RISKS[risk](x)
        t = r.exponential(1.0, n) * np.exp(-h)
    return x.astype("float32"), np.minimum(t, c).astype(float), (t <= c).astype(int), h


LOW_DIM = ["flchain", "gbsg", "metabric", "nwtco", "support"]


def load_real(name, root=os.path.join(os.path.dirname(__file__), "data")):
    """Covariates, observed times and event indicators of a real cohort."""
    from pycox import datasets

    if name in ("gbsg", "metabric", "support"):
        df = getattr(datasets, name).read_df()
        x, t, e = df.drop(columns=["duration", "event"]), df["duration"], df["event"]
    elif name == "flchain":  # 'chapter' (cause of death) is recorded after the outcome and is excluded
        df = datasets.flchain.read_df(processed=False).dropna(subset=["creatinine"])
        df["sex"] = (df["sex"] == "M").astype(int)
        x = df[["age", "sex", "sample.yr", "kappa", "lambda", "flc.grp", "creatinine", "mgus"]]
        t, e = df["futime"].clip(lower=0.5), df["death"]
    elif name == "nwtco":
        df = datasets.nwtco.read_df(processed=False)
        x, t, e = df[["instit", "histol", "stage", "study", "age"]], df["edrel"].clip(lower=0.5), df["rel"]
    else:  # high-dimensional cohorts exported by data_high.R
        df = pd.read_csv(os.path.join(root, "high", f"{name}.csv.gz"))
        x, t, e = df.iloc[:, 2:], df["time"], df["status"]
    return x.values.astype("float32"), t.values.astype(float), e.values.astype(int)


def csis(x, t, e, k, chunk=256):
    """Concordance screening (Cheng et al., 2024): the k columns with the largest |C_j - 1/2|."""
    i, j = np.nonzero((t[:, None] < t[None, :]) & (e[:, None] == 1))
    score = np.concatenate([
        np.abs((np.sign(x[i, a:a + chunk] - x[j, a:a + chunk]) + 1).mean(0) / 2 - 0.5)
        for a in range(0, x.shape[1], chunk)
    ])
    return np.argsort(-score, kind="stable")[:k]
