"""O1 -- forecasting. Reproduces one cell of Table I (and Table II).

    python experiments/run_forecasting.py --dataset Sectors --model k_svd
    python experiments/run_forecasting.py --all                    # every cell

Trains the configuration that the paper's grid search selected on validation
MAE, which is stored in configs/forecasting.json, and reports test MAE per
horizon averaged over three seeds. 

Results are appended to results/forecasting.csv.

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
from kvnn.build import (build_model, build_operator,            # noqa: E402
                        FAMILIES, ALL_FAMILIES)
from kvnn.data import load_dataset, naive_forecast             # noqa: E402
from kvnn.train import (train_model, evaluate, count_parameters,  # noqa: E402
                        regression_metrics)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(ROOT, "configs")


def _read(name):
    """Load a config, dropping the "_comment" documentation keys.

    The configs carry their own explanations; stripping keys that start with
    "_" here means callers can iterate a config as a plain mapping of entries.
    """
    with open(os.path.join(CFG, name)) as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


def load_configs():
    """(shared training settings, dataset properties, selected models)."""
    return _read("shared.json"), _read("datasets.json"), _read(
        "forecasting.json")


def align_for(dcfg):
    """Common window end, shared by every model and reference of a dataset.

    It must cover the largest T searched AND the seasonal-naive reference,
    which internally needs `season + max(horizon)` steps of history. If it
    covered only max(T), the seasonal reference would be scored on shifted
    targets and its MAE would be subtly wrong.
    """
    a = max(dcfg["T_grid"])
    if dcfg["season"]:
        a = max(a, dcfg["season"] + max(dcfg["steps"]))
    return a


def reference_maes(dset, dcfg, T_align=None):
    """Best of the trivial predictors, on exactly the same windows/targets.

    Persistence and seasonal-naive are only defined where the target is a
    future value of the input; on the variance sets it is a different variable,
    so only the training mean is admissible.
    """
    T_align = T_align or align_for(dcfg)
    steps = dcfg["steps"]
    Xtr, ytr, _, _, Xte, yte, _, N = load_dataset(
        dcfg["file"], T=T_align, steps=steps,
        n_timesteps=dcfg["n_timesteps"], t_align=T_align,
        vnn_type="stationary")
    out = {}
    # The training mean is exactly 0 after standardising with training
    # statistics, so the "predict the training mean" reference is the zero
    # vector. 
    cands = {"train-mean": torch.zeros_like(yte)}
    if dcfg["x_eq_y"]:
        cands["persistence"] = naive_forecast(Xte, steps, T_align, N)
        if dcfg["season"]:
            cands["snaive"] = naive_forecast(Xte, steps, T_align, N,
                                             season=dcfg["season"])
    for name, pred in cands.items():
        m = regression_metrics(yte, pred)
        out[name] = [m[f"MAE_step_{j+1}"] for j in range(len(steps))]
    best = min(out, key=lambda k: float(np.mean(out[k])))
    return out[best], best


def run_cell(dset, model, shared, dsets, fore, epochs=None, device="cpu",
             seeds=None, verbose=False):
    """Train one (dataset, model) cell over all seeds; return a result dict."""
    dcfg, mcfg = dsets[dset], fore[dset][model]
    cfg = dict(shared)
    cfg.update({k: v for k, v in mcfg.items() if not k.startswith("_")})
    cfg["vnn_type"] = model
    steps = dcfg["steps"]
    t_align = align_for(dcfg)

    data = load_dataset(dcfg["file"], T=cfg["T"], steps=steps,
                        n_timesteps=dcfg["n_timesteps"], t_align=t_align,
                        vnn_type=model)
    Xtr, ytr, Xv, yv, Xte, yte, Ys, N = data
    F_in, F_out = Xtr.shape[-1], len(steps)

    C = build_operator(cfg, Xtr, N, device)
    per_seed = []
    for seed in (seeds or shared["seeds"]):
        torch.manual_seed(seed)
        np.random.seed(seed)
        m = build_model(cfg, F_in, F_out, N, device)
        t0 = time.time()
        val, eps = train_model(m, C, (Xtr, ytr, Xv, yv), cfg, device,
                               epochs=epochs or cfg["epochs"],
                               patience=cfg["patience"], verbose=verbose)
        met = evaluate(m, C, Xte, yte, Ys, cfg, device)
        per_seed.append(met)
        print(f"    seed {seed}: val {val:.4f}  test MAE {met['MAE']:.4f}  "
              f"({eps} ep, {time.time()-t0:.0f}s)", flush=True)

    npar = count_parameters(m)
    row = dict(dataset=dset, model=model, label=ALL_FAMILIES[model],
               n_params=npar, T=cfg["T"], K=cfg["K"],
               hidden="-".join(map(str, cfg["hidden_sizes"])),
               R=cfg.get("R"), lambda_group=cfg["lambda_group"])
    for j, h in enumerate(steps):
        vals = [s[f"MAE_step_{j+1}"] for s in per_seed]
        row[f"h{h}_mean"] = float(np.mean(vals))
        row[f"h{h}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["LargeCap", "Sectors", "NN5",
                                         "CzeLan", "AQWan"])
    p.add_argument("--model", choices=list(ALL_FAMILIES),
                   help="stationary_direct is buildable but has no entry in "
                        "configs/forecasting.json, so it needs its "
                        "hyperparameters supplied by hand; it is not part of "
                        "any table")
    p.add_argument("--all", action="store_true",
                   help="every (dataset, model) cell of Table I")
    p.add_argument("--epochs", type=int, default=None,
                   help="override the 600-epoch cap (use a small value for a "
                        "smoke test)")
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available()
                   else "cpu")
    p.add_argument("--out", default=os.path.join(ROOT, "results",
                                                 "forecasting.csv"))
    a = p.parse_args()

    shared, dsets, fore = load_configs()
    if a.all:
        cells = [(d, m) for d in dsets for m in FAMILIES]
    elif a.dataset and a.model:
        cells = [(a.dataset, a.model)]
    else:
        p.error("give --dataset and --model, or --all")

    rows = []
    for ds, mdl in cells:
        print(f"\n=== {ds} / {ALL_FAMILIES[mdl]} ===", flush=True)
        rows.append(run_cell(ds, mdl, shared, dsets, fore, a.epochs,
                             a.device, a.seeds))

    # reference predictor, once per dataset touched
    refs = []
    for ds in sorted({d for d, _ in cells}):
        vals, which = reference_maes(ds, dsets[ds])
        r = dict(dataset=ds, model="ref", label="Ref.", n_params=0,
                 T=None, K=None, hidden=None, R=None, lambda_group=None)
        for j, h in enumerate(dsets[ds]["steps"]):
            r[f"h{h}_mean"], r[f"h{h}_std"] = vals[j], 0.0
        refs.append(r)
        print(f"\n{ds}: reference = {which}, "
              f"MAE x10 = {[round(10*v, 2) for v in vals]}")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df = pd.DataFrame(rows + refs)
    if os.path.exists(a.out):
        old = pd.read_csv(a.out)
        keep = ~old.set_index(["dataset", "model"]).index.isin(
            df.set_index(["dataset", "model"]).index)
        df = pd.concat([old[keep.tolist()], df], ignore_index=True)
    df.to_csv(a.out, index=False)
    print(f"\nwrote {a.out}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
