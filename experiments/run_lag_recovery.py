"""O3 -- does group sparsity find the informative lag?

    python experiments/run_lag_recovery.py            # the three testable delays
    python experiments/run_lag_recovery.py --q 4      # just one

Generates a moving-average process whose ONLY non-zero lagged covariance is at
tau = q,

    x_t = eps_t + 0.9 * Q eps_{t-q},   eps_t ~ N(0, I_N),

so every other lag's estimated block is pure estimation noise, and checks that
the penalty g(H) keeps the true lag and drops the rest.

FIVE DESIGN POINTS:

  * A MOVING-AVERAGE generator. For an autoregressive process C_tau != 0 at
    every lag, so there is no sparse ground truth to recover.

  * Q SYMMETRIC ORTHOGONAL, with a FIXED number of -1 eigenvalues. Symmetric
    makes every C_tau symmetric, so in the symmetric/skew basis the skew half
    of each lag is exactly zero and the lag is carried by ONE Kronecker term --
    the recovery question is then "does the penalty keep that term", with no
    ambiguity about how a lag may split across its two groups.
    The count of -1s is pinned because it controls how much
    signal the lag-q block can carry. For an involution tr(Q) = N - 2k, the
    predictor of x_{t+q} needs Theta^2 while the lag-q block supplies Theta, and
    the alignment between them is tr(Q)/N. Pinning
    k = N // 4 leaves the eigenvector basis random and the alignment at 0.5.

  * ORTHOGONAL Q AT COEFFICIENT 0.9. Every singular value equals 0.9, which is
    the most signal per unit of spectral norm -- enough to learn, while keeping
    the MA polynomial invertible from a finite window. 

  * HORIZON = q, with a "last" temporal readout. Predicting x_{t+q} from a
    window read at its last position makes the shifts the optimal predictor
    needs exactly {0, q} -- the support of C_tau. This requires 2q > T-1, so at
    T = 6 only q in {3, 4, 5} is testable.

  * K = 1, ONE FILTER TAP. At K = 2 each term is applied twice, and in the
    symmetric/skew basis (A + A^T)^2 contains a partial identity -- a
    pass-through that helps the fit whatever lag the term belongs to, so no term
    is ever prunable and recovery fails outright. (The directed basis is immune
    because a shift squared has a zero diagonal.) One tap removes the confound.

The training protocol is the one used for the main results: proximal steps on
g(H), a relative prune applied to a copy before each validation pass, and the
epoch whose pruned copy validated best. See kvnn/train.py.

Writes results/lag_recovery.csv, one row per (q, lambda_g, seed), holding the
per-lag share of retained coefficient mass.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kvnn.build import build_model                              # noqa: E402
from kvnn.covariance import (compute_covariance, kron_group_lags,  # noqa: E402
                             n_kron_terms)
from kvnn.sparsity import group_norms_per_layer                 # noqa: E402
from kvnn.train import train_model                              # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def symmetric_orthogonal(N, seed):
    """A random involution V diag(+-1) V^T with exactly N//4 entries of -1.

    Orthogonal, so every singular value is 1 and the invertibility/signal
    argument in the module docstring is untouched; symmetric, so C_tau is
    symmetric; and tr(Q) = N - 2*(N//4) != 0, so the lag-q block stays
    informative. See the module docstring for why the count is fixed.
    """
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(N, N, generator=g))
    k = max(1, N // 4)
    sgn = torch.ones(N)
    sgn[torch.randperm(N, generator=g)[:k]] = -1.0
    return (Q * sgn) @ Q.T


def ma_process(q, N, n, seed, coeff=0.9):
    """x_t = eps_t + coeff * Q eps_{t-q}, Q symmetric orthogonal. (n, N)."""
    Th = {0: torch.eye(N), q: coeff * symmetric_orthogonal(N, seed)}
    ge = torch.Generator().manual_seed(seed + 12345)
    eps = torch.randn(n + q, N, generator=ge)
    X = torch.zeros(n, N)
    for j, M in Th.items():
        X += eps[q - j: q - j + n] @ M.T
    return X


def make_windows(X, T, horizon):
    """Window, standardise on the training prefix, split 60/20/20."""
    n, N = X.shape
    M = n - T - horizon + 1
    Xw = torch.stack([X[i:i + T] for i in range(M)]).reshape(M, T * N, 1)
    yw = torch.stack([X[i + T + horizon - 1] for i in range(M)]).unsqueeze(1)
    a, b = int(.6 * M), int(.8 * M)
    mu, sd = Xw[:a].mean(), Xw[:a].std()
    Xw, yw = (Xw - mu) / sd, (yw - mu) / sd
    return (Xw[:a], yw[:a], Xw[a:b], yw[a:b], Xw[b:], yw[b:]), M, a


def per_lag_mass(gnorms, T, family):
    """Share of retained coefficient mass carried by each lag, excluding 0.

    THE MASS IS SUMMED over a lag's two Kronecker terms. 
    Lag 0 is excluded from the total.
    """
    labels = kron_group_lags(T, family)
    mass = np.zeros(T)
    for r, (lag, _) in enumerate(labels):
        mass[lag] += float(gnorms[r])
    total = mass[1:].sum() or 1.0
    return {t: float(mass[t] / total) for t in range(1, T)}


def run_one(q, lam, seed, args, device="cpu"):
    T, N = args.T, args.N
    X = ma_process(q, N, args.n, seed)
    (Xtr, ytr, Xv, yv, Xte, yte), M, n_tr = make_windows(X, T, horizon=q)

    R = n_kron_terms(args.model, T, None)
    terms = compute_covariance(Xtr, args.cov_norm, args.model, T=T, R=R, N=N)
    C = [(A.to(device), B.to(device)) for A, B in terms]

    cfg = dict(vnn_type=args.model, T=T, R=None, K=args.K,
               hidden_sizes=[args.hidden], hidden_mlp_sizes=[args.hidden, 8],
               dropout=0.0, lr=args.lr, batch=args.batch,
               lambda_group=lam, prune_alpha=args.prune_alpha,
               cov_norm=args.cov_norm, time_readout="last", ar_skip=True)
    torch.manual_seed(seed)          # same seed, so the draw and the
    model = build_model(cfg, 1, 1, N, device)   # initialisation move together
    # patience = epochs: never stop early, so every epoch is a candidate and
    # the selection is over the whole budget. lr_schedule=False keeps the
    # proximal step size constant -- see kvnn/train.py.
    val, eps = train_model(model, C, (Xtr, ytr, Xv, yv), cfg, device,
                           epochs=args.epochs, patience=args.epochs,
                           lr_schedule=False)

    gn = group_norms_per_layer(model)[0].cpu().numpy()
    mass = per_lag_mass(gn, T, args.model)
    kept = sorted(t for t in range(1, T) if mass[t] > 0)
    return dict(q=q, lam=lam, seed=seed, model=args.model, T=T, N=N, n=args.n,
                M_total=M, M_train=n_tr, val=val, epochs=eps,
                n_retained=int((gn > 0).sum()), R=R,
                kept_lags=";".join(map(str, kept)),
                gnorms=";".join(f"{v:.6g}" for v in gn),
                **{f"mass_lag{t}": round(mass[t], 4) for t in range(1, T)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--q", type=int, nargs="+", default=[3, 4, 5],
                   help="true lag(s); only 3,4,5 are testable at T=6")
    p.add_argument("--lams", type=float, nargs="+", default=[2.0],
                   help="group-sparsity weights. 2.0 is the published value; "
                        "everything in [1.5, 3.0] recovers all three lags")
    p.add_argument("--model", default="stationary",
                   choices=["stationary", "stationary_direct"],
                   help="which stationary basis to filter with. The paper "
                        "reports 'stationary' (symmetric/skew)")
    p.add_argument("--T", type=int, default=6)
    p.add_argument("--N", type=int, default=8)
    p.add_argument("--n", type=int, default=20000,
                   help="raw samples; ~1.2e4 training windows after the split")
    p.add_argument("--hidden", type=int, default=16)
    p.add_argument("--K", type=int, default=1,
                   help="filter taps. Must be 1 -- see the module docstring")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--prune_alpha", type=float, default=0.1)
    p.add_argument("--cov_norm", default="spectral")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                   help="each seed draws a NEW process AND a new "
                        "initialisation, so the spread across them is the "
                        "spread over independent replications of the whole "
                        "experiment -- not over initialisations of one lucky "
                        "draw. This is what the published figure averages.")
    p.add_argument("--out", default=os.path.join(ROOT, "results",
                                                 "lag_recovery.csv"))
    a = p.parse_args()

    for q in a.q:
        if 2 * q <= a.T - 1:
            print(f"WARNING: q={q} needs 2q > T-1 = {a.T-1}; the optimal "
                  f"predictor's shifts fall outside the covariance support, "
                  f"so this delay is not testable and will not recover.")

    rows = []
    for q in a.q:
        for lam in a.lams:
            for seed in a.seeds:
                r = run_one(q, lam, seed, a)
                rows.append(r)
                share = {k: v for k, v in r.items()
                         if k.startswith("mass_lag") and v > 0}
                print(f"q={q} lam={lam} seed={seed}: kept lags "
                      f"[{r['kept_lags']}]  {r['n_retained']} of {r['R']} "
                      f"blocks  mass {share}", flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"\nwrote {a.out}")
    cols = [f"mass_lag{t}" for t in range(1, a.T)]
    print("\nmean over seeds, share of retained mass per lag:")
    print(df.groupby("q")[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
