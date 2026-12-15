# Kronecker coVariance Neural Networks — replication code

Code to reproduce the experiments in the paper *Kronecker coVariance Neural
Networks*, with instructions for obtaining the data.


---

## Structure

```
configs/        the selected hyperparameters and the fixed training settings
kvnn/           the library: covariance estimators, filters, models, training
experiments/    one script per experiment (O1–O3 in the paper)
data/           description and instruction to download and preprocess
                the five datasets (see data/README.md for details)
```

---

## Data

See `data/README.md` for details on downloading and preprocessing datasets. 


---

## Reproducing experiments

Each experiment has its own script, which writes its results as CSV files
under `results/` (created on first run).

### O1 — Forecasting (Tables I, II)

```bash
python experiments/run_forecasting.py --dataset Sectors --model k_svd
python experiments/run_forecasting.py --all          # all 35 cells
```

Trains the selected configuration for three seeds and reports test MAE per
horizon. Results are appended to `results/forecasting.csv`, overwriting the
cells you recompute and leaving the rest.


### O2 — Stability (Figure 2)

```bash
python experiments/run_stability.py --dataset Sectors
python experiments/run_stability.py --all
```

Each model is trained once on the full-sample operator and then **frozen**; the
covariance is re-estimated from a contiguous block of `M` consecutive samples
and substituted in. Since nothing but the operator changes, the measured
degradation isolates estimation error from what was learned.


### O3 — Lag recovery (Figure 3, left)

```bash
python experiments/run_lag_recovery.py
```

A moving-average process whose only non-zero lagged covariance is at `τ = q`;
checks that the group-sparsity penalty keeps that lag and drops the rest, at
`λ_g = 2` over three seeds. The script's
docstring explains the five design choices the experiment depends on — the
moving-average generator, the symmetric-orthogonal `Q` with a pinned number of
`-1` eigenvalues, the coefficient 0.9, `horizon = q`, and `K = 1` — each of
which the experiment does not work without.

---

## Models

| `--model` | Paper name | Operator it filters |
|---|---|---|
| `stationary` | **KVNN-S** | stationary Kronecker estimator, symmetric/skew, `R = 2T-1` |
| `k_svd` | **KVNN-LR** | low-rank Kronecker estimator, `R` selected on validation |
| `l` | LVNN | full joint covariance, coefficients tied across lags |
| `st` | STVNN | temporal window, no delayed cross-covariances |
| `standard` | VNN | single snapshot covariance (`T` pinned to 1) |
| `stpca` | ST-PCA | project on top-`q` eigenvectors, then forecast |
| `lstm` | LSTM | no covariance at all |

Every family shares the same head MLP, dropout, temporal readout, optimiser and
autoregressive skip, so a difference between families is a difference of
architecture and never of training.


## Requirements and hardware

Python ≥ 3.9 with the packages in `requirements.txt` (PyTorch, NumPy, pandas,
scikit-learn). Everything runs on CPU; a GPU is used
automatically when available (`--device`). 

```bash
pip install -r requirements.txt
```


## License

This code is released under the GNU General Public License v3.0. See
[`LICENSE`](LICENSE) for the full text.
