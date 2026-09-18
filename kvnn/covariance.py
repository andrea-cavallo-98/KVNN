"""Spatiotemporal covariance estimators.

Representations of the joint covariance of a windowed multivariate series, all
built from the same last-snapshot series:

  full               the unstructured (NT x NT) sample covariance
                                                      ->  ST-PCA, KVNN-LR
  stationary         R = 2T-1 Kronecker terms, one SYMMETRIC and one
                     SKEW-SYMMETRIC per lag              ->  KVNN-S
  stationary_direct  the same operator and the same R = 2T-1, split by shift
                     DIRECTION instead of by symmetry    ->  not in the paper
  low-rank           R terms from the truncated SVD of the permuted covariance,
                     following Tsiligkaridis & Hero (2013)  ->  KVNN-LR

The Kronecker variants return the FACTORED form [(A_r, B_r)]: forming
A_r (x) B_r explicitly costs O(N^2 T^2) memory and buys nothing, since the
filter applies the factors separately.
"""
import torch


def _spectral_norm(M, eps=1e-12):
    return torch.linalg.matrix_norm(M, 2).clamp_min(eps)


def spatiotemporal_covariance(X, T):
    """Unstructured joint covariance of T stacked consecutive observations.

    Args:
        X: (N, n_samples) series, variables by time.
        T: window length.
    Returns:
        (N*T, N*T) symmetric covariance.
    """
    n_variables, n_samples = X.shape
    n_ext = n_samples - T + 1
    Y = torch.cat([X[:, i:i + n_ext] for i in range(T)], dim=0)
    Y = Y - Y.mean(dim=1, keepdim=True)
    C = (Y @ Y.T) / (n_ext - 1)
    return 0.5 * (C + C.T)


def _lag_covariances(X, T):
    """Sample lag covariances C_t = E[x_{s+t} x_s^T] for t = 0 .. T-1.

    The one estimation step both stationary bases share: only T spatial
    matrices are ever estimated, whatever basis the 2T-1 terms are expressed
    in.
    """
    n_variables, n_samples = X.shape
    Xc = X - X.mean(dim=1, keepdim=True)
    C = []
    for t in range(T):
        C_t = (Xc[:, t:] @ Xc[:, :n_samples - t].T) / (n_samples - t - 1)
        if t == 0:
            C_t = 0.5 * (C_t + C_t.T)       # kill float-level asymmetry
        C.append(C_t)
    return C


def _shift_matrix(T, t, dtype, device):
    """D_t: the T x T matrix with ones on the t-th SUPERdiagonal."""
    D = torch.zeros(T, T, dtype=dtype, device=device)
    idx = torch.arange(T - t)
    D[idx, idx + t] = 1.0
    return D


def spatiotemporal_cov_kronecker_symskew(X, T):
    """Stationary Kronecker representation: R = 2T-1 symmetric/skew terms.

    Writing D_t for the t-th superdiagonal shift and C_t for the sample lag-t
    cross-covariance:

        r = 0            (I_T,          C_0)
        lag t, "sym"     (D_t + D_t^T,  (C_t + C_t^T) / 2)
        lag t, "skew"    (D_t^T - D_t,  (C_t - C_t^T) / 2)

    and the two lag-t terms sum to exactly what the directed basis gives (see
    the module docstring), so the reconstructed covariance is identical.

    Args:
        X: (N, n_samples) series.
        T: window length.
    Returns:
        (terms, A_list, B_list) with terms = [(A_r, B_r)] of length 2T-1.
    """
    C = _lag_covariances(X, T)
    dtype, device = X.dtype, X.device

    A_list, B_list = [], []
    A0 = torch.zeros(T, T, dtype=dtype, device=device)
    A0.fill_diagonal_(1.0)
    A_list.append(A0)
    B_list.append(C[0])

    for t in range(1, T):                       # symmetric / co-movement part
        D = _shift_matrix(T, t, dtype, device)
        A_list.append((D + D.T).contiguous())
        B_list.append((0.5 * (C[t] + C[t].T)).contiguous())

    for t in range(1, T):                       # skew / lead-lag part
        D = _shift_matrix(T, t, dtype, device)
        A_list.append((D.T - D).contiguous())
        B_list.append((0.5 * (C[t] - C[t].T)).contiguous())

    terms = [(A_list[i], B_list[i]) for i in range(len(A_list))]
    return terms, A_list, B_list


def kron_group_lags(T, vnn_type="stationary"):
    """(lag, part) label of each Kronecker group r, for the stationary bases.

    Both bases order their 2T-1 terms the same way, so the lag map is shared;
    only the name of the second half differs. Used to aggregate group norms
    into a per-lag mass and to report the split within a lag.
    """
    if vnn_type == "stationary":
        second, first = "skew", "sym"
    elif vnn_type == "stationary_direct":
        second, first = "lower", "upper"
    else:
        raise ValueError(f"no lag labelling for vnn_type {vnn_type!r}")
    out = [(0, "lag0")]
    out += [(t, first) for t in range(1, T)]
    out += [(t, second) for t in range(1, T)]
    return out


def spatiotemporal_cov_kronecker(X, T):
    """Stationary Kronecker representation: R = 2T-1 directed terms.

    Under stationarity the joint covariance is block-Toeplitz, with block
    (i, j) equal to C_{i-j} where C_tau = E[x_{s+tau} x_s^T]. Since
    C_{-tau} = C_tau^T and C_tau != C_tau^T for a multivariate series, each lag
    needs TWO Kronecker terms -- the upper diagonal carries C_tau^T and the
    lower carries C_tau -- giving R = 1 + 2(T-1) = 2T-1.

    Note that only T distinct spatial matrices are ESTIMATED (C_0 .. C_{T-1});
    the 2T-1 terms reuse them, and the count grows because the filter weights
    each diagonal independently.

    Args:
        X: (N, n_samples) series.
        T: window length.
    Returns:
        (terms, A_list, B_list) with terms = [(A_r, B_r)] of length 2T-1.
    """
    C = _lag_covariances(X, T)
    tmax = T - 1

    A_list, B_list = [], []
    A0 = torch.zeros(T, T, dtype=X.dtype, device=X.device)
    A0.fill_diagonal_(1.0)
    A_list.append(A0)
    B_list.append(C[0])

    # Upper diagonals: block (i, i+t) of the window covariance is C_t^T.
    for t in range(1, tmax + 1):
        A_list.append(_shift_matrix(T, t, X.dtype, X.device))
        B_list.append(C[t].T.contiguous())

    # Lower diagonals: block (i+t, i) is C_t.
    for t in range(1, tmax + 1):
        A_list.append(_shift_matrix(T, t, X.dtype, X.device).T.contiguous())
        B_list.append(C[t])

    terms = [(A_list[i], B_list[i]) for i in range(len(A_list))]
    return terms, A_list, B_list


def kron_decomposition_from_spatiotemporal(X, T, R=None, return_singvals=True):
    """Low-rank Kronecker expansion (Tsiligkaridis & Hero, 2013).

    Permutes the joint covariance so that P(A (x) B) = vec(A) vec(B)^T, then
    truncates its SVD at R. The singular values are deliberately NOT absorbed
    into B_r: they span three orders of magnitude, so absorbing them leaves
    every term past the first numerically inert (operator norm ~1e-3), the
    model cannot respond to R at all, and group sparsity prunes high-r blocks
    because they are small rather than because they are uninformative. The
    learnable coefficients supply the per-term weight instead.

    Args:
        X: (N, n_samples) series.
        T: window length.
        R: number of retained terms; None keeps all.
    Returns:
        (Sigma, terms) or (Sigma, terms, singular_values).
    """
    Sigma = spatiotemporal_covariance(X, T)
    n = X.shape[0]

    M = torch.empty((T * T, n * n), dtype=Sigma.dtype, device=Sigma.device)
    for i in range(T):
        for j in range(T):
            M[i * T + j, :] = Sigma[i * n:(i + 1) * n,
                                    j * n:(j + 1) * n].reshape(-1)

    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    R = S.shape[0] if R is None else min(R, S.shape[0])
    terms = [(U[:, r].reshape(T, T).contiguous(),
              Vh[r, :].reshape(n, n).contiguous()) for r in range(R)]
    return (Sigma, terms, S) if return_singvals else (Sigma, terms)


def normalize_kron_terms(terms, mode="spectral", eps=1e-12):
    """Rescale factored Kronecker terms so the filter sees a sane operator.

    mode="spectral": every ||A_r||, ||B_r|| = 1. Bounds the filter's Lipschitz
        constant, matches the scale the baselines get, and makes group-sparsity
        norms comparable across r. Used for all forecasting experiments.
    mode="lag0": divide every B_r by ||B_0||, so the relative magnitude of each
        lag survives. Use when the decay of ||C_tau|| with tau matters.
    mode="none": no rescaling.
    """
    if mode == "none":
        return terms
    if mode == "spectral":
        return [(A / _spectral_norm(A, eps), B / _spectral_norm(B, eps))
                for A, B in terms]
    if mode == "lag0":
        b0 = _spectral_norm(terms[0][1], eps)
        return [(A / _spectral_norm(A, eps), B / b0) for A, B in terms]
    raise ValueError(f"unknown cov_norm {mode!r}")


def n_kron_terms(vnn_type, T, R):
    """Number of Kronecker terms a model actually uses.

    For either stationary basis this is 2T-1 and is NOT free: the estimator
    keeps every lag the window admits, and which of them matter is decided by
    the group-sparsity penalty rather than by a fixed cutoff. 
    """
    if vnn_type in ("stationary", "stationary_direct"):
        return 2 * (T - 1) + 1
    if vnn_type in ("k_svd", "stpca"):
        return R                # for stpca, R carries the retained dimension q
    return T


def compute_covariance(X, cov_norm, vnn_type, T=None, R=None, N=None):
    """Covariance representation for one model family.

    Args:
        X: (batch, N*T, F) windowed input; only the most recent snapshot of
           each window is used, which is the series the model was trained on.
        cov_norm: see normalize_kron_terms.
        vnn_type: one of standard/st/l/stpca/stationary/stationary_direct/
           k_svd/lstm.
    Returns:
        a single (N,N) or (NT,NT) matrix, a list of factored Kronecker terms,
        or None for the sequence baseline.
    """
    if vnn_type in ("standard", "l", "st", "stpca"):
        C = torch.cov(X.squeeze().T)
        C = 0.5 * (C + C.T)
        if cov_norm in ("spectral", "lag0"):
            C = C / _spectral_norm(C)
        return C

    if vnn_type in ("stationary", "stationary_direct"):
        Xcov = X[:, -N:].squeeze().T   # most recent snapshot of each window
        build = (spatiotemporal_cov_kronecker_symskew
                 if vnn_type == "stationary" else spatiotemporal_cov_kronecker)
        terms, _, _ = build(Xcov, T)
        return normalize_kron_terms(terms, cov_norm)

    if vnn_type == "k_svd":
        Xcov = X[:, -N:].squeeze().T
        _, terms, _ = kron_decomposition_from_spatiotemporal(Xcov, T, R)
        return normalize_kron_terms(terms, cov_norm)

    if vnn_type == "lstm":
        return None             # the sequence baseline never sees a covariance

    raise ValueError(f"no covariance defined for vnn_type {vnn_type!r}")
