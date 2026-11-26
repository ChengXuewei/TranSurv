"""Interaction maps of fitted TranSurv encoders (Section 3.2) and their per-replicate recovery of the
interacting pairs, against null designs with the same covariates and no interaction.

    python run.py map && python attention.py
"""

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import run

TRUE = {"risk-product": [(1, 2)], "rho-0.5": [(1, 20), (6, 16)], "risk-linear": [(1, 2)], "add-0.5": [(1, 20), (6, 16)]}
TITLES = {"risk-product": r"$h_0=x_1x_2$", "rho-0.5": r"$h_0=x_1x_{20}+x_6x_{16}$, $\rho=0.5$"}


def maps():
    out = {}
    for f in glob.glob(os.path.join(run.HERE, "results", "map", "*.json")):
        row = next(r for r in json.load(open(f)) if "map" in r)
        out.setdefault(row["task"][0], []).append(np.array(row["map"]))
    return out


def recovery(m, pairs):
    """Rank of the weakest true pair among all pairs (1 = top), and whether the true pairs are the top pairs
    among the pairs of their own covariates."""
    iu = np.triu_indices(len(m), 1)
    order = np.argsort(-m[iu], kind="stable")
    rank = {(i + 1, j + 1): r + 1 for r, (i, j) in enumerate(zip(iu[0][order], iu[1][order]))}
    worst = max(rank[p] for p in pairs)
    active = sorted({v for p in pairs for v in p})
    within = sorted(((i, j) for i in active for j in active if i < j), key=lambda p: rank[p])
    return worst, set(within[:len(pairs)]) == set(pairs)


if __name__ == "__main__":
    M = maps()
    lines = []
    for s, pairs in TRUE.items():
        rec = np.array([recovery(m, pairs) for m in M[s]], dtype=float)
        top = np.mean(rec[:, 0] <= len(pairs))
        lines.append(f"{s}: replicates {len(rec)}, true pairs on top {top:.2f}, among own covariates {rec[:, 1].mean():.2f}, "
                     f"median rank {np.median(rec[:, 0]):.0f}")
    open(os.path.join(run.HERE, "results", "tables", "pairs.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    plt.rcParams.update({"font.size": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "font.family": "serif",
                         "font.serif": ["Nimbus Roman", "TeX Gyre Termes"], "mathtext.fontset": "stix"})
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f7f9fc", "#9ec5f4", "#2a78d6", "#0d366b"])
    fig, axes = plt.subplots(1, 2, figsize=(4.4, 2.15), constrained_layout=True)
    for ax, s in zip(axes, TITLES):
        im = ax.imshow(np.mean(M[s], 0), cmap=cmap, vmin=0, origin="upper", extent=(0.5, 20.5, 20.5, 0.5))
        for i, j in TRUE[s]:
            for a, b in ((i, j), (j, i)):
                ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, ec="#e34948", lw=1.2))
        ax.set(xticks=[1, 5, 10, 15, 20], yticks=[1, 5, 10, 15, 20], xlabel="covariate $j$", ylabel="covariate $i$")
        ax.set_title(TITLES[s])
    fig.colorbar(im, ax=axes, shrink=0.85, label=r"scaled $\sum_a\;|(A_a)_{ij}|$")
    fig.savefig(os.path.join(run.HERE, "figures", "interaction_coefficients.pdf"))
