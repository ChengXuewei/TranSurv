# TranSurv: Cox regression with feature-token Transformers

TranSurv is a Cox proportional hazards model whose log-risk is computed by a feature-token Transformer.
Each covariate becomes a token, attention models the interactions between covariates within a subject,
and the full-cohort partial likelihood compares the resulting scores across the subjects at risk.
Every attention head encodes pairwise interactions through a low-rank coefficient matrix that can be
read off after fitting. A cross-validated calibration slope on the readout and the Breslow baseline
turn the fitted score into survival curves.

This repository contains the implementation of TranSurv and of every comparison method, the scripts that
download and prepare all datasets, the experiment runner with its random seeds, the per-replicate
results and the scripts that produce every table and figure of the paper

> Xuewei Cheng, Shu Kay Ng and Hong Wang. *Cox regression with feature-token Transformers.*

## Contents

| File | Purpose |
|---|---|
| `transurv.py` | The TranSurv encoder (feature tokens, one or more Transformer blocks, mean pooling, linear readout) and its interaction map |
| `survival.py` | Cox partial likelihood (Breslow ties), linear Cox fit, Breslow baseline, calibration slope, training loops, concordance and integrated Brier score |
| `baselines.py` | Perceptron (DeepSurv, DeepHit), token-wise ablation, SurvTRACE and CoFormerSurv encoders |
| `data.py` | Simulation designs, loading of the clinical and genomic cohorts, concordance screening |
| `run.py` | Experiment runner: every model on every simulated replicate or cross-validation fold |
| `plots.py` | Tables (`results/tables/*.tex`) and figures (`figures/*.pdf`) from the results |
| `attention.py` | Interaction maps (Figure 4) and pair recovery (`results/tables/pairs.txt`) |
| `data_high.R` | Download and export of the ten genomic cohorts to `data/high/` |
| `slurm/` | Slurm scripts for CPU and GPU workers |
| `results/` | Per-replicate results (`<experiment>/<task>.json`) and the generated table rows |
| `figures/` | Figures of the paper; `transurv_architecture.tex` is the TikZ source of Figure 1 |

## Installation

```bash
conda create -n TranSurv python=3.10
conda activate TranSurv
pip install -r requirements.txt
```

A GPU is used when available. The genomic cohorts additionally require R with the packages `Biobase`,
`data.table` and `randomForestSRC`.

## Data

* The five clinical cohorts (`flchain`, `gbsg`, `metabric`, `nwtco`, `support`) are downloaded by pycox
  on first use.
* The ten genomic cohorts (`Transbig`, `vdx`, `DBCD`, `vdv`, `GSE13507`, `GSE9891`, `TCGAmirna`, `TCGA`,
  `AML`, `DLBCL`) are created from versioned Bioconductor and CRAN releases by

  ```bash
  Rscript data_high.R
  ```

## Using TranSurv on new data

```python
import numpy as np
import torch
import survival as sv
from transurv import TranSurv

# x_fit, x_val, x_test: standardized covariates (float32); y_*: follow-up times; e_*: event indicators
tensor = lambda a, dtype=torch.float32: torch.as_tensor(np.asarray(a), dtype=dtype)
xf, xv, xt = tensor(x_fit), tensor(x_val), tensor(x_test)
yf, yv = tensor(y_fit, torch.float64), tensor(y_val, torch.float64)
ef, ev = tensor(e_fit), tensor(e_val)

torch.manual_seed(0)
net = TranSurv(in_features=xf.shape[1], d_model=32, nhead=2, dim_feedforward=64)
sv.train_full(net, lambda: sv.cox_nll(net(xf), yf, ef), lambda: sv.cox_nll(net(xv), yv, ev), lam=1e-4)

with torch.no_grad():
    h_train = torch.cat([net(xf), net(xv)]).view(-1).double().numpy()
    h_test = net(xt).view(-1).double().numpy()
base = sv.breslow(h_train, np.r_[y_fit, y_val], np.r_[e_fit, e_val])
surv = sv.cox_surv(h_test, base)       # survival curves: times x test subjects
A = net.interaction_map()              # scaled interaction coefficients of the first block
```

`run.fit` and `run.calibrated` add the configuration search and the cross-validated calibration slope
used in the paper.

## Reproducing the paper

Each experiment writes one JSON file per task to `results/<experiment>/`. Several workers can run at the
same time, since they claim tasks through lock files. Delete `results/*/*.lock` before restarting an
interrupted run.

| Command | Paper |
|---|---|
| `python run.py sim` | Tables 1, 2, 3 and 7, Figure 2 |
| `python run.py real high` | Tables 5 and 6, Figure 3, Section 5.3 |
| `python run.py high --models TranSurv-HPO --reps 2 --tag hpo` | extended search with 72 configurations (Section 5.3) |
| `python run.py sens` | `nwtco` horizons and conditional censoring weights (Section 5.3) |
| `python run.py reg` | Table 8, Figure 5 (middle and right) |
| `python run.py enc` | Figure 5 (left) |
| `python run.py map && python attention.py` | Figure 4 and the pair recovery in Section 5.4 |
| `python plots.py` | all tables and the remaining figures from `results/` |

On a Slurm cluster, submit from the repository root, for example

```bash
sbatch slurm/cpu.sbatch "sim real high reg" --skip n-8000
sbatch --mem=12G --cpus-per-task=6 --array=0-19 slurm/cpu.sbatch sim --only n-8000
```

The options `--models`, `--reps`, `--only`, `--skip` and `--tag` of `run.py` restrict a run to some
models, repetitions or settings, and `--tag` writes the results of a partial rerun to
`<task>.<tag>.json`, which `plots.py` merges over the original rows.

Each result row records the model, the test C-index (`cindex`), the integrated Brier score (`ibs`), the
validation loss, the selected configuration and the running time. Simulations with a known log-risk also
record the log hazard-ratio error (`J`) and the training and population Cox risks of the fitted and the
true scores.
