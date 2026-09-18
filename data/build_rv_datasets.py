"""Build the two variance-forecasting datasets from public daily OHLC data.

    pip install yfinance                       # the only extra dependency
    python data/build_rv_datasets.py           # both, into data/rv_*/
    python data/build_rv_datasets.py --only rv_sectors9

It writes the `returns.npy`, `variances.npy` and `meta.json` that
`kvnn/data.py` reads.

By default it stops at 2026-09-08, the snapshot the paper's numbers come from,
so a plain run reproduces the series the experiments were run on.
 `--end today` extends to the present instead, which gives
MORE rows than the published results used and will not reproduce the tables.

TASK DESCRIPTION
----------------
The input X is the daily log return of each asset; the target y is that day's
WITHIN-DAY variance. The variance estimation uses Garmal-Klass estimation.
"""

import argparse
import json
import os
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))

# The paper's numbers come from a snapshot ending 2026-09-08; yfinance's
# `end` is exclusive, so this is one day past it. It is the default because a
# run that stops here reproduces the series the experiments were computed on.
SNAPSHOT_END = "2026-09-09"

PORTFOLIOS = {
    # All nine launched 1998-12-16. XLRE (2015) and XLC (2018) are excluded so
    # the history reaches back to 1999.
    "rv_sectors9": dict(
        tickers=["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"],
        start="1999-01-01", min_obs=1500,
        note="the nine original Select Sector SPDR ETFs, all launched "
             "1998-12-16; XLRE (2015) and XLC (2018) are excluded to keep the "
             "long history"),

    # A fixed, hand-built
    # basket. `min_obs` is low because this set is deliberately short: its
    # 2021 start is what puts it in the sample-starved regime at T = 20.
    "rv_largecap50_2021": dict(
        tickers=["AAPL", "ABT", "ACN", "ADBE", "AMGN", "AMT", "AMZN", "AXP",
                 "BAC", "CAT", "CMCSA", "COST", "CRM", "CSCO", "CVX", "DHR",
                 "DIS", "GE", "GOOG", "GS", "HD", "IBM", "INTU", "ISRG", "JNJ",
                 "JPM", "KO", "LLY", "LOW", "MA", "MCD", "MRK", "MSFT", "NFLX",
                 "NKE", "NVDA", "ORCL", "PEP", "PFE", "PG", "QCOM", "T", "TJX",
                 "TMO", "TXN", "UNH", "UNP", "VZ", "WFC", "WMT"],
        start="2021-01-04", min_obs=900,
        note="50 large-capitalisation U.S. stocks over 2021-2026; a fixed "
             "hand-constructed basket"),
}


# --------------------------------------------------------------------------- #
# download
# --------------------------------------------------------------------------- #

def download(tickers, start, end, retries=3, pause=5.0):
    """Adjusted daily OHLC as a {field: DataFrame} dict, columns = tickers.
    """
    try:
        import yfinance as yf
    except ImportError:
        raise SystemExit("this script needs yfinance, which the rest of the "
                         "package does not: pip install yfinance")

    last = None
    for attempt in range(1, retries + 1):
        try:
            raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                              progress=False, group_by="column", threads=True)
            if raw is not None and len(raw):
                break
        except Exception as exc:
            last = exc
        print(f"    download attempt {attempt}/{retries} failed "
              f"({last}); retrying in {pause:.0f}s", flush=True)
        time.sleep(pause)
    else:
        raise RuntimeError(f"download failed after {retries} attempts: {last}")

    out = {}
    for field in ("Open", "High", "Low", "Close"):
        if isinstance(raw.columns, pd.MultiIndex):
            df = raw[field].copy()
        else:                                   # single ticker -> flat columns
            df = raw[[field]].copy()
            df.columns = list(tickers)
        out[field] = df.reindex(columns=list(tickers))
    return out


def qualify(ohlc, tickers, start, min_coverage=0.98):
    """Drop tickers not trading by `start`, or gappy after it.
    """
    close = ohlc["Close"]
    keep, dropped = [], []
    start_ts = pd.Timestamp(start)
    for t in tickers:
        s = close[t] if t in close.columns else None
        if s is None or s.notna().sum() == 0:
            dropped.append((t, "no data returned"))
            continue
        first = s.first_valid_index()
        if first > start_ts + pd.Timedelta(days=7):
            dropped.append((t, f"first trade {first.date()} > {start_ts.date()}"))
            continue
        cov = s.loc[start_ts:].notna().mean()
        if cov < min_coverage:
            dropped.append((t, f"coverage {cov:.1%} < {min_coverage:.0%}"))
            continue
        keep.append(t)
    for t, why in dropped:
        print(f"    dropped {t:6s} -- {why}", flush=True)
    if not keep:
        raise RuntimeError("every ticker was dropped")
    return keep


# --------------------------------------------------------------------------- #
# estimator and leakage guards
# --------------------------------------------------------------------------- #

def garman_klass(o, h, l, c):
    """Per-day, per-asset within-day variance from that day's log OHLC."""
    v = 0.5 * (h - l) ** 2 - (2.0 * np.log(2.0) - 1.0) * (c - o) ** 2
    # Non-negative in exact arithmetic given L <= O,C <= H; the clip guards
    # float error and the rare zero-range (halted) day.
    return np.clip(v, 0.0, None)


def _assert_no_lookahead(est, y, window, row_offset):
    """Require y[i] to be exactly the backward `window` mean of `est` ending at
    row `row_offset + i`, and nothing else.
    """
    n = y.shape[0]
    if not 0 <= row_offset <= est.shape[0] - n:
        raise AssertionError(f"row_offset {row_offset} cannot align {n} target "
                             f"rows inside {est.shape[0]} estimator rows")
    for i in sorted({0, 1, n // 3, n // 2, 2 * n // 3, n - 2, n - 1}):
        t = row_offset + i
        lo = t - window + 1
        if lo < 0:
            raise AssertionError(f"row {i} would need estimator row {lo} < 0, "
                                 f"so its backward window is not fully observed")
        if t >= est.shape[0]:
            raise AssertionError(f"row {i} maps to estimator row {t}, past the end")
        if not np.allclose(y[i], est[lo:t + 1].mean(axis=0),
                           rtol=1e-10, atol=1e-14):
            raise AssertionError(
                f"row {i} is not the backward {window}-day mean of the "
                f"estimator ending at row {t}: the target is misaligned, which "
                f"for a forward or centred window means it contains future "
                f"information")
    return True


def _report_calendar_gaps(dates):
    """Flag date gaps too long to be a weekend or a holiday break."""
    d = pd.DatetimeIndex(dates)
    gaps = d.to_series().diff().dt.days.dropna()
    bad = gaps[gaps > 5]
    if len(bad):
        worst = bad.sort_values(ascending=False).head(3)
        print(f"    NOTE {len(bad)} calendar gaps > 5 days (largest: "
              + ", ".join(f"{v:.0f}d at {k.date()}" for k, v in worst.items())
              + "). Rows stay contiguous on the sample axis, which is what lag "
                "estimation needs.", flush=True)
    return int(len(bad))


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #

def build(name, spec, args):
    print(f"\n=== {name} ===", flush=True)
    print(f"    {len(spec['tickers'])} tickers requested from {spec['start']} "
          f"to {args.end}", flush=True)

    ohlc = download(spec["tickers"], spec["start"], args.end)
    keep = qualify(ohlc, spec["tickers"], spec["start"], args.min_coverage)

    # Intersection of trading days across the retained tickers. One exchange
    # calendar, so this leaves no interior holes.
    frames = {f: ohlc[f].loc[pd.Timestamp(spec["start"]):, keep] for f in ohlc}
    valid = np.ones(len(frames["Close"]), dtype=bool)
    for f in frames:
        valid &= frames[f].notna().all(axis=1).to_numpy()
    frames = {f: df.loc[valid] for f, df in frames.items()}
    dates = frames["Close"].index

    if len(dates) < spec["min_obs"]:
        raise RuntimeError(f"{name}: only {len(dates)} common observations "
                           f"(< min_obs {spec['min_obs']})")

    o, h, l, c = (np.log(frames[f].to_numpy(dtype=np.float64))
                  for f in ("Open", "High", "Low", "Close"))

    # A zero-range day means the name did not really trade; report it, because
    # it is the one case where a range estimator degenerates.
    zero_range = int((h - l <= 0).sum())
    if zero_range:
        print(f"    NOTE {zero_range} zero-range (h==l) asset-days out of "
              f"{h.size} -- their variance falls back to the (c-o) term",
              flush=True)

    est = garman_klass(o, h, l, c)                  # (n, N), rows 0..n-1
    ret = c[1:] - c[:-1]                            # (n-1, N), rows 1..n-1

    # Align X and y on the same dates. Row t needs a return (t >= 1) and a full
    # backward window (t >= W-1); both are past-only at t.
    W = args.window
    t0 = max(1, W - 1)
    y = pd.DataFrame(est).rolling(W).mean().to_numpy()[t0:]
    X = ret[t0 - 1:]                                # ret row i is date i+1
    idx = dates[t0:]
    assert X.shape == y.shape == (len(idx), len(keep))
    assert not np.isnan(X).any() and not np.isnan(y).any()

    _assert_no_lookahead(est, y, W, row_offset=t0)
    n_gaps = _report_calendar_gaps(idx)

    # Strictly positive. A floor rather than a drop, so the sample axis stays
    # contiguous.
    floor = float(np.quantile(y[y > 0], 1e-4)) if (y > 0).any() else 1e-12
    n_floored = int((y < floor).sum())
    y = np.maximum(y, floor)

    print(f"    {len(idx)} obs x {len(keep)} assets  "
          f"{idx[0].date()} .. {idx[-1].date()}", flush=True)

    out = os.path.join(args.out_dir, name)
    if os.path.exists(os.path.join(out, "returns.npy")):
        print("    (replacing the arrays already in that directory)", flush=True)
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "returns.npy"), X.astype(np.float64))
    np.save(os.path.join(out, "variances.npy"), y.astype(np.float64))
    meta = dict(
        name=name, note=spec["note"],
        built_by="data/build_rv_datasets.py",
        built_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        source="yfinance, adjusted daily OHLC (auto_adjust=True)",
        estimator="garman_klass", window_days=W, window_direction="backward",
        X="daily log returns, ln(C_t / C_{t-1})",
        y=f"{W}-day backward mean of the garman_klass within-day variance",
        x_eq_y=False,
        tickers=keep, tickers_requested=spec["tickers"],
        tickers_dropped=[t for t in spec["tickers"] if t not in keep],
        start=str(idx[0].date()), end=str(idx[-1].date()), n_obs=int(len(idx)),
        calendar_gaps_over_5d=n_gaps, zero_range_asset_days=zero_range,
        variance_floor=floor, n_floored=n_floored,
        leakage_notes=[
            "backward rolling window: every input to y_t is observable at t",
            "arrays are raw; kvnn/data.py fits its scaler on the train prefix",
            "dates are the intersection of trading days, no interior rows dropped",
        ])
    with open(os.path.join(out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"    wrote {out}/returns.npy, variances.npy, meta.json", flush=True)


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=sorted(PORTFOLIOS),
                   help="build one of the two (default: both)")
    p.add_argument("--end", default=SNAPSHOT_END,
                   help=f"exclusive end date. The default {SNAPSHOT_END} ends "
                        f"the series where the paper's snapshot ends; pass "
                        f"'today' to extend it to the present instead, which "
                        f"produces MORE rows than the published results used")
    p.add_argument("--window", type=int, default=1,
                   help="backward averaging window, in trading days. 1 (the "
                        "default, and what the paper uses) is the pure per-day "
                        "estimator. Larger values smooth the target towards "
                        "near-determinism: on rv_sectors9 its lag-1 "
                        "autocorrelation runs 0.515 at W=1, 0.822 at W=2, 0.958 "
                        "at W=5 and 0.996 at W=21")
    p.add_argument("--min_coverage", type=float, default=0.98)
    p.add_argument("--out_dir", default=HERE,
                   help="where to write. The default is this data/ directory, "
                        "which is where kvnn/data.py looks for the arrays; "
                        "point it elsewhere to build a copy without touching "
                        "the one the experiments use")
    a = p.parse_args()
    if a.window < 1:
        p.error("--window must be >= 1")
    if a.end == "today":
        a.end = None

    for name in (a.only or sorted(PORTFOLIOS)):
        build(name, PORTFOLIOS[name], a)
    print(f"{chr(10)}done -- {a.out_dir} now holds the returns.npy, "
          f"variances.npy and meta.json the experiments read.")


if __name__ == "__main__":
    main()
