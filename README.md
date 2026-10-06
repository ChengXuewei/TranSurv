# TranSurv

TranSurv: Transformer-Based Cox Regression with Generalization Bound

Estimating a flexible risk function from right-censored survival data remains challenging. The classical Cox proportional hazards model assumes a linear log-risk function and may therefore fail to capture complex covariate relationships, whereas discrete-time deep survival models are subject to time-discretization bias and may require large samples for stable estimation. We propose TranSurv, a Transformer-based nonparametric Cox-type model for continuous-time survival analysis. TranSurv represents the log-risk function using a self-attention architecture, enabling the modeling of nonlinear effects and global dependencies among covariates, and estimates the model through a regularized negative partial log-likelihood. We establish a nonasymptotic generalization bound for TranSurv based on Rademacher complexity, providing theoretical guarantees for a deep survival model under right censoring. Simulation studies and analyses of multiple real-world survival data sets demonstrate the predictive performance and robustness of TranSurv compared with existing survival methods.




## Environment

* CUDA 12.6
* torch 2.5.1+cu121
* torchvision   0.20.1+cu121

## Create a virtual environment with conda

```bash
conda create -n TranSurv python=3.9.20
conda activate TranSurv
pip install -r requirements.txt
```

