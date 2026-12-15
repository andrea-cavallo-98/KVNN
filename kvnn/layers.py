import torch
from torch import nn
import math


def kron_taps(K):
    """
    Ordered list of (k1, k2) power pairs used by a Kronecker coVariance Filter.

    This is the filter of eq. (6), A_r^k (x) B_r^k, so the two powers are tied
    and the frequency response depends on the product of the temporal and
    spatial eigenvalues. k_filtering below is written against a general list of
    (k1, k2) pairs, so an untied variant would only need a different list here.

    The (0, 0) pair is deliberately excluded: it applies the identity for every
    Kronecker term r, so keeping it inside the r-indexed weights would spend R
    parameters on a single degree of freedom (and would make the group-sparsity
    norm incomparable across r). KronCovFilter handles it with one shared tap.
    """
    return [(k, k) for k in range(1, K + 1)]


def k_filtering(X, H, H0, C, taps, T, N, bias=None):
    """
    Filtering operation for KVNN, evaluated without materialising the powers.

    The output is accumulated inside the power recursion, so peak memory is
    O(n_samples * NT * F_in) instead of O(R * (K+1) * n_samples * NT * F_in),
    and the Kronecker products are never formed: each power costs O(N^2 T) and
    O(N T^2) via the identity (A (x) B) vec(Xm) = vec(A Xm B^T).

    Parameters:
        X (torch.tensor) : input data.
            shape: number of samples x NT x number of input features

        H (torch.tensor) : weights of the r-indexed taps.
            shape: number of output features x number of taps x number of input features x R

        H0 (torch.tensor) : weight of the shared identity tap (k1 = k2 = 0).
            shape: number of output features x number of input features

        C (list of tuples) : Kronecker terms as factored pairs (A_r, B_r) with
            A_r (T x T) and B_r (N x N).

        taps (list of tuples) : the (k1, k2) power pairs, aligned with dim 1 of H.

        bias (torch.tensor) : bias to add to output.
            shape: number of output features

    Returns:
        U (torch.tensor) : output data
            shape: number of samples x NT x number of output features
    """
    if not (isinstance(C[0], (tuple, list)) and len(C[0]) == 2):
        raise ValueError(
            "k_filtering requires the factored Kronecker representation, i.e. a list of "
            "(A_r, B_r) pairs. Call compute_covariance(..., factored=True)."
        )

    n_samples, NT, F_in = X.shape
    R = H.shape[-1]
    if len(C) < R:
        raise ValueError(f"got {len(C)} Kronecker terms but the filter expects R={R}")

    tap_pos = {p: i for i, p in enumerate(taps)}
    K1max = max((p[0] for p in taps), default=0)
    K2max = max((p[1] for p in taps), default=0)

    # shared identity tap
    U = torch.einsum("oi,bni->bno", H0, X)

    Xm = X.view(n_samples, T, N, F_in).permute(0, 3, 1, 2)  # (n, F_in, T, N)

    for r in range(R):
        A_r, B_r = C[r]
        B_rT = B_r.transpose(-1, -2)
        Zt = Xm  # A_r^{k1} applied so far
        for k1 in range(K1max + 1):
            Z = Zt  # A_r^{k1} X (B_r^{k2})^T
            for k2 in range(K2max + 1):
                idx = tap_pos.get((k1, k2))
                if idx is not None:
                    Zf = Z.permute(0, 2, 3, 1).reshape(n_samples, NT, F_in)
                    U = U + torch.einsum("oi,bni->bno", H[:, idx, :, r], Zf)
                if k2 < K2max:
                    Z = torch.matmul(Z, B_rT)
            if k1 < K1max:
                Zt = torch.matmul(A_r, Zt)

    if bias is not None:
        U = U + bias

    return U


def st_filtering(X, H, C, bias=None):
    """
    Filtering operation for STVNN

    Parameters:
        X (torch.tensor) : input data matrix.
            shape: number of nodes x number of samples x number of input features

        H (torch.tensor) : neural network learnable weights.
            shape: number of output features x filter order K + 1 x number of input features x T

        C (torch.tensor) : covariance matrix.
            shape: number of nodes N x number of nodes N

        bias (torch.tensor) : bias to add to output.
            shape: number of output features

    Returns:
        U (torch.tensor) : output data
            shape: number of nodes x number of samples x number of output features
    """

    F_out, K, F_in, T = H.shape
    n_samples, N = X.shape[0], X.shape[1]

    if C.is_sparse:
        X = X.permute((1,0,2)).reshape(N,F_in * n_samples)

    Z = [X.clone()]

    for k in range(K-1):
        if C.is_sparse:
            X = torch.sparse.mm(C, X)
        else:
            X = torch.matmul(C, X)
        Z.append(X.clone())

    Z = torch.stack(Z) # K x n_samples x N x F_in
    if C.is_sparse:
        Z = Z.reshape(K, N, n_samples, F_in).permute((0,2,1,3))

    Z = Z.unsqueeze(-1) # Add time dimension
    zt = Z[:, T-1:]
    for t in range(1,T):
        zt = torch.cat((Z[:, T-t-1:-t], zt), dim = 4) # K x (n_samples-T+1) x N x F_in x T

    U = H.reshape(F_out, (K)*F_in*T) @ zt.permute((0,3,4,1,2)).reshape(((K)*F_in*T,N * (n_samples-T+1)))
    U = U.reshape((F_out, (n_samples-T+1), N)).permute((1,2,0)) # n_samples x N x F_out

    if bias is not None:
        U = U + bias

    return U


def filtering(X, H, C, bias=None):
    """
    Filtering operation for a VNN.

    Parameters:
        X (torch.tensor) : input data matrix.
            shape: number of nodes x number of samples x number of input features

        H (torch.tensor) : neural network learnable weights.
            shape: number of output features x filter order K + 1 x number of input features

        C (torch.tensor) : covariance matrix.
            shape: number of nodes N x number of nodes N

        bias (torch.tensor) : bias to add to output.
            shape: number of output features

    Returns:
        U (torch.tensor) : output data
            shape: number of nodes x number of samples x number of output features
    """

    F_out, K, F_in = H.shape
    n_samples, N, _ = X.shape

    if C.is_sparse:
        X = X.permute((1,0,2)).reshape(N,F_in * n_samples)

    Z = [X.clone()]

    for k in range(K-1):
        if C.is_sparse:
            X = torch.sparse.mm(C, X)
        else:
            X = torch.matmul(C, X)
        Z.append(X.clone())

    Z = torch.stack(Z) # (K+1) x n_samples x N x F_in
    if C.is_sparse:
        Z = Z.reshape(K, N, n_samples, F_in).permute((0,2,1,3))

    U = H.reshape(F_out, (K)*F_in) @ Z.permute((0,3,1,2)).reshape(((K)*F_in,N * n_samples))
    U = U.reshape((F_out, n_samples, N)).permute((1,2,0)) # n_samples x N x F_out

    if bias is not None:
        U = U + bias

    return U


def _uniform_(param, stdv):
    if param is not None:
        param.data.uniform_(-stdv, stdv)


class CovFilter(nn.Module):
    """
    Covariance filter for VNN and LVNN.
    """

    def __init__(self, in_feat, out_feat, K, bias = True):
        """
        Input:
            in_feat: number of input features

            out_feat: number of output features

            K: order of filter

            bias (bool): whether to use bias or not
        """

        super().__init__()
        self.K = K
        self.H = nn.parameter.Parameter(torch.Tensor(out_feat, K + 1, in_feat))

        if bias:
            self.bias = nn.parameter.Parameter(torch.Tensor(out_feat))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()


    def reset_parameters(self):
        # The layer sums in_feat * (K + 1) terms, so the scale has to account for
        # both, otherwise the pre-activations grow with the filter bank width.
        fan_in = self.H.shape[2] * self.H.shape[1]
        stdv = 1. / math.sqrt(fan_in)
        _uniform_(self.H, stdv)
        _uniform_(self.bias, stdv)


    def forward(self, X, C):

        U = filtering(X, self.H, C, bias=self.bias)
        return U


class ExtCovFilter(nn.Module):
    """
    Spatiotemporal covariance filter for STVNN.
    """

    def __init__(self, in_feat, out_feat, K, T, vnn_type="st", bias = True):
        """
        Input:
            in_feat: number of input features

            out_feat: number of output features

            K: order of filter

            bias (bool): whether to use bias or not

            T: temporal window of the filter

            vnn_type: st for STVNN
        """

        super().__init__()

        if vnn_type != "st":
            raise NotImplementedError(
                f"ExtCovFilter only implements the STVNN filter, got vnn_type={vnn_type}. "
                "Kronecker filters are implemented by KronCovFilter."
            )

        self.vnn_type = vnn_type
        self.K = K
        self.H = nn.parameter.Parameter(torch.Tensor(out_feat, K + 1, in_feat, T))
        self.T = T

        if bias:
            self.bias = nn.parameter.Parameter(torch.Tensor(out_feat))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()


    def reset_parameters(self):
        # The layer sums in_feat * (K + 1) * T terms.
        fan_in = self.H.shape[2] * self.H.shape[1] * self.H.shape[3]
        stdv = 1. / math.sqrt(fan_in)
        _uniform_(self.H, stdv)
        _uniform_(self.bias, stdv)


    def forward(self, X, C):

        U = st_filtering(X, self.H, C, bias=self.bias)
        return U


class KronCovFilter(nn.Module):
    """
    Kronecker coVariance Filter (KVF).

    Learns one coefficient per (Kronecker term r, power k), plus a single
    shared coefficient for the identity tap. Distinct coefficients per r are
    what let the filter weight each lag and direction separately
    """

    def __init__(self, in_feat, out_feat, K, R, T, N, bias=True):
        super().__init__()
        self.taps = kron_taps(K)
        self.K = K
        self.R = R
        self.T = T
        self.N = N

        self.H = nn.parameter.Parameter(torch.Tensor(out_feat, len(self.taps), in_feat, R))
        self.H0 = nn.parameter.Parameter(torch.Tensor(out_feat, in_feat))

        if bias:
            self.bias = nn.parameter.Parameter(torch.Tensor(out_feat))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()


    def reset_parameters(self):
        # The layer sums in_feat * (n_taps * R + 1) terms; with R = 2T-1 and a
        # filter bank of 16 features that is a few hundred, so ignoring it (as
        # 1/sqrt(K) does) puts the pre-activations orders of magnitude too high.
        fan_in = self.H.shape[2] * (len(self.taps) * self.R + 1)
        stdv = 1. / math.sqrt(fan_in)
        _uniform_(self.H, stdv)
        _uniform_(self.H0, stdv)
        _uniform_(self.bias, stdv)


    def group_norms(self):
        """
        L2 norm of the r-th block of coefficients, for group sparsity.

        No epsilon inside the sqrt: the proximal step produces *exact* zeros, and
        an epsilon floors the reported norm at its square root (1e-12 -> 1e-6),
        so every zeroed block reads back as nonzero and the retained-block count
        is always R. Callers that need a differentiable norm at zero add their own
        epsilon (see sparsity.compute_group_lasso_loss).
        """
        return torch.linalg.norm(self.H.reshape(-1, self.H.shape[-1]), dim=0)


    def forward(self, X, C):
        return k_filtering(X, self.H, self.H0, C, self.taps, self.T, self.N, self.bias)
