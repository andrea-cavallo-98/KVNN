"""O2 -- stability to finite-sample covariance error (Fig. 2).

    python experiments/run_stability.py --dataset Sectors
    python experiments/run_stability.py --all

Protocol. Each model is trained ONCE with the operator estimated from the full
training series, then FROZEN. We re-estimate the operator from a contiguous
block of M consecutive training samples and feed it to the same weights. Since
nothing but the covariance changes, what is measured is the contribution of the
operator alone, not a difference in what was learned.

Blocks are CONTIGUOUS and start at a uniformly random offset. 

Writes results/stability/stability_<dataset>.csv.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kvnn.build import build_model                              # noqa: E402
from kvnn.covariance import (n_kron_terms, normalize_kron_terms,  # noqa: E402
                             spatiotemporal_cov_kronecker,
                             spatiotemporal_cov_kronecker_symskew,
                             kron_decomposition_from_spatiotemporal,
                             spatiotemporal_covariance, _spectral_norm)
from kvnn.data import load_dataset                              # noqa: E402
from kvnn.train import train_model, select_batch, regression_metrics  # noqa: E402
from run_forecasting import load_configs, align_for, _read       # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The families Figure 2 draws. `stationary_direct` can be added on the command
# line (--models) to check the symmetric/skew basis against its directed
# counterpart; the default list is what the paper reports.
MODELS = ["stationary", "k_svd"]


def last_snapshot(Xwin, N):
    """(M, N*T, 1) windows -> (M, N) series of the most recent snapshot.

    This is the series the covariance is estimated from, so re-estimating from
    a slice of it reproduces exactly the operator the model was trained with.
    """
    return Xwin[:, -N:, 0]


def terms_for(family, series, T, R, cov_norm):
    """The Kronecker terms `family` filters with, from one block."""
    if family == "stationary":
        terms, _, _ = spatiotemporal_cov_kronecker_symskew(series.T, T)
    elif family == "stationary_direct":
        terms, _, _ = spatiotemporal_cov_kronecker(series.T, T)
    elif family == "k_svd":
        _, terms, _ = kron_decomposition_from_spatiotemporal(
            series.T, T, R, return_singvals=True)
    else:
        raise ValueError(family)
    return normalize_kron_terms(terms, cov_norm)


def joint_from_block(series, T):
    """Unit-norm joint covariance, for the ST-PCA eigenbasis."""
    C = spatiotemporal_covariance(series.T, T)
    return C / _spectral_norm(C)


def stpca_eig(C, device=None):
    """Eigendecomposition sorted descending.

    Computed once per covariance and reused for every q: the projector for each
    q is a different slice of the same eigenvector matrix, and eigh is
    O((NT)^3), which dominates the loop on the wider datasets.
    """
    if device is not None and device != "cpu":
        C = C.to(device)
    w, V = torch.linalg.eigh(C.double())
    order = torch.argsort(w, descending=True)
    return w[order], V[:, order].float()


def run_dataset(dset, args, device):
    shared, dsets, _ = load_configs()
    scfg = _read("stability.json")
    dcfg = dsets[dset]
    steps, t_align = dcfg["steps"], align_for(dcfg)
    rng = np.random.default_rng(args.seed)
    rows = []

    for T in dcfg["T_grid"]:
        t0 = time.time()
        data = load_dataset(dcfg["file"], T=T, steps=steps,
                            n_timesteps=dcfg["n_timesteps"],
                            t_align=t_align, vnn_type="stationary")
        Xtr, ytr, Xv, yv, Xte, yte, Ys, N = data
        series = last_snapshot(Xtr, N).cpu()
        M_full = series.shape[0]
        F_in, F_out = Xtr.shape[-1], len(steps)

        nte = min(args.n_test, Xte.shape[0])
        xte, yte_b = Xte[:nte].to(device), yte[:nte].to(device)

        # ---- train each model once, on the full-sample operator ----------- #
        ref, mdl = {}, {}
        for fam in args.models:
            cfg = dict(shared)
            cfg.update(scfg)
            cfg.update(vnn_type=fam, T=T,
                       R=(args.lr_rank if fam == "k_svd" else None))
            R = n_kron_terms(fam, T, args.lr_rank)
            tt = terms_for(fam, series, T, R, cfg["cov_norm"])
            ref[fam] = [(A.to(device), B.to(device)) for A, B in tt]
            torch.manual_seed(args.seed)
            m = build_model(cfg, F_in, F_out, N, device)
            val, eps = train_model(m, ref[fam], (Xtr, ytr, Xv, yv), cfg,
                                   device, epochs=args.epochs,
                                   patience=args.patience)
            m.eval()
            mdl[fam] = (m, cfg)
            with torch.no_grad():
                mae0 = regression_metrics(yte_b, m(xte, ref[fam]))["MAE"]
            print(f"  T={T:3d} {fam:<6} R={R:3d} val {val:.4f} ({eps} ep)  "
                  f"ref MAE {mae0:.4f}", flush=True)
            mdl[fam] = (m, cfg, mae0)

        # ---- ST-PCA: fixed basis, learned head ---------------------------- #
        cfg = dict(shared)
        cfg.update(scfg)
        qf = min(args.pca_q, N * T)
        cfg.update(vnn_type="stpca", T=T, R=qf)
        ref_joint = joint_from_block(series, T).to(device)
        torch.manual_seed(args.seed)
        pca_m = build_model(cfg, F_in, F_out, N, device)
        val, eps = train_model(pca_m, ref_joint, (Xtr, ytr, Xv, yv), cfg,
                               device, epochs=args.epochs,
                               patience=args.patience)
        pca_m.eval()
        with torch.no_grad():
            pca_mae0 = regression_metrics(yte_b, pca_m(xte, ref_joint))["MAE"]
        print(f"  T={T:3d} {'stpca':<6} q={qf:3d} val {val:.4f} ({eps} ep)  "
              f"ref MAE {pca_mae0:.4f}", flush=True)

        Mmax = int(args.max_M_frac * M_full)
        Mgrid = sorted({int(v) for v in np.geomspace(
            max(args.min_M, T + 5), Mmax, args.n_M)})
        print(f"       N={N} M in [{Mgrid[0]}, {Mgrid[-1]}] of {M_full} "
              f"({time.time()-t0:.0f}s setup)", flush=True)

        for M in Mgrid:
            acc = {f: [] for f in args.models}
            pca = []
            for _ in range(args.n_runs):
                s0 = int(rng.integers(0, max(1, M_full - M)))
                blk = series[s0:s0 + M]
                with torch.no_grad():
                    for fam in args.models:
                        m, c, _ = mdl[fam]
                        R = n_kron_terms(fam, T, args.lr_rank)
                        tt = terms_for(fam, blk, T, R, c["cov_norm"])
                        tt = [(A.to(device), B.to(device)) for A, B in tt]
                        acc[fam].append(
                            regression_metrics(yte_b, m(xte, tt))["MAE"])
                    Cj = joint_from_block(blk, T).to(device)
                    pca.append(regression_metrics(
                        yte_b, pca_m(xte, Cj))["MAE"])
            row = dict(dset=dset, T=T, N=N, M=M, M_full=M_full,
                       cov_norm=scfg["cov_norm"], lr_rank=args.lr_rank,
                       pca_fore_q=qf, pca_mae=np.mean(pca),
                       pca_mae_std=np.std(pca), pca_mae_ref=pca_mae0)
            for fam in args.models:
                row[f"{fam}_mae"] = float(np.mean(acc[fam]))
                row[f"{fam}_mae_std"] = float(np.std(acc[fam]))
                row[f"{fam}_mae_ref"] = mdl[fam][2]
            rows.append(row)
            print(f"    M={M:6d}  MAE: "
                  + "  ".join(f"{f} {row[f'{f}_mae']:.4f}"
                              for f in args.models)
                  + f"  pca {row['pca_mae']:.4f}", flush=True)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["LargeCap", "Sectors", "NN5",
                                         "CzeLan", "AQWan"])
    p.add_argument("--all", action="store_true")
    p.add_argument("--models", nargs="+", default=MODELS,
                   choices=["stationary", "stationary_direct", "k_svd"],
                   help="Kronecker families to perturb. ST-PCA is always "
                        "included -- it is the comparison the figure exists "
                        "for.")
    p.add_argument("--n_runs", type=int, default=20,
                   help="blocks drawn per M; the band comes from these")
    p.add_argument("--n_M", type=int, default=9)
    p.add_argument("--min_M", type=int, default=64)
    p.add_argument("--max_M_frac", type=float, default=0.90)
    p.add_argument("--n_test", type=int, default=256)
    p.add_argument("--pca_q", type=int, default=32)
    p.add_argument("--lr_rank", type=int, default=8, help="R for KVNN-LR")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available()
                   else "cpu")
    p.add_argument("--out_dir", default=os.path.join(ROOT, "results",
                                                     "stability"))
    a = p.parse_args()

    _, dsets, _ = load_configs()
    targets = list(dsets) if a.all else ([a.dataset] if a.dataset else None)
    if not targets:
        p.error("give --dataset or --all")

    os.makedirs(a.out_dir, exist_ok=True)
    for ds in targets:
        print(f"\n=== {ds} on {a.device} ===", flush=True)
        df = run_dataset(ds, a, a.device)
        out = os.path.join(a.out_dir, f"stability_{ds}.csv")
        df.to_csv(out, index=False)
        print(f"wrote {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
