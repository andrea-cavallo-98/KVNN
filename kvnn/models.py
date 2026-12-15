import torch
from torch import nn
from .layers import CovFilter, ExtCovFilter, KronCovFilter
import torch.nn.functional as F
from copy import deepcopy


VALID_TASKS = ("regression", "classification")


def _check_task(task):
    # B0: this used to default to "classification", which silently put a
    # LogSoftmax on the output of a forecasting model. LogSoftmax is shift
    # invariant, so the output level became unlearnable and the prediction was
    # pinned at -log(N). Make it explicit and validated instead.
    if task not in VALID_TASKS:
        raise ValueError(f"task must be one of {VALID_TASKS}, got {task!r}")
    return task


class TimeReadout(nn.Module):
    """
    Collapses the temporal axis of a (batch, T, N, F) representation to
    (batch, N, F).

    mode="linear"  : learn a full linear map over the T*F flattened axis (M4).
                     The softmax alternative is a convex combination driven by a
                     single T-vector shared across every node and feature, which
                     discards the trajectory (velocity, phase) that a multi-step
                     head needs.
    mode="softmax" : the original readout, kept for ablation.
    mode="last"    : take the most recent time step.
    mode="mean"    : plain average.
    """

    def __init__(self, T, n_feat, mode="linear"):
        super().__init__()
        if mode not in ("linear", "softmax", "last", "mean"):
            raise ValueError(f"unknown time_readout {mode!r}")
        self.mode = mode
        self.T = T
        self.n_feat = n_feat
        if mode == "linear":
            self.mix = nn.Linear(T * n_feat, n_feat)
        elif mode == "softmax":
            self.weights = nn.Parameter(torch.ones(T))
            self.softmax = nn.Softmax(dim=0)

    def forward(self, X, T, N):
        n_samples, _, n_hidden = X.shape
        X = X.reshape(n_samples, T, N, n_hidden)
        if self.mode == "linear":
            X = X.permute(0, 2, 1, 3).reshape(n_samples, N, T * n_hidden)
            return self.mix(X)
        if self.mode == "softmax":
            w = self.softmax(self.weights)
            return torch.einsum("t,btnf->bnf", w, X)
        if self.mode == "last":
            return X[:, -1]
        return X.mean(dim=1)


class _CovNetBase(nn.Module):
    """Shared plumbing for the VNN family: head, readouts, AR skip, forward tail."""

    def _init_common(self, hidden_sizes, hidden_mlp_sizes, dropout, task_level,
                     node_readout, device, use_batch_norms, use_layer_norms,
                     task, T, N, pred_horizon, time_readout, ar_skip,
                     needs_time_readout):
        self.dropout = dropout
        self.nonlinearity = nn.LeakyReLU(0.1)
        self.task_level = task_level
        self.node_readout = node_readout
        self.device = device
        self.use_batch_norms = use_batch_norms
        self.use_layer_norms = use_layer_norms
        self.task = _check_task(task)
        self.T = T
        self.N = N
        self.pred_horizon = pred_horizon

        self.logSoftmax = nn.LogSoftmax(dim=1)
        # Only the models whose representation still carries the time axis need a
        # temporal readout; creating it unconditionally would add dead parameters.
        self.time_readout = (
            TimeReadout(T, hidden_sizes[-1], mode=time_readout) if needs_time_readout else None
        )

        # M3: learnable persistence bypass. Initialised to exact
        # persistence, so the trunk starts by fitting the residual.
        self.ar_skip = nn.Linear(1, pred_horizon) if ar_skip else None
        if self.ar_skip is not None:
            with torch.no_grad():
                self.ar_skip.weight.fill_(1.0)
                self.ar_skip.bias.zero_()

        hidden_mlp_sizes = deepcopy(hidden_mlp_sizes)
        if node_readout == "cat":
            hidden_mlp_sizes[0] = hidden_mlp_sizes[0] * N

        self.mlp = nn.ModuleList()
        for l in range(1, len(hidden_mlp_sizes)):
            self.mlp.append(nn.Linear(hidden_mlp_sizes[l - 1], hidden_mlp_sizes[l]))
            self.init_weights(self.mlp[-1])
        self.mlp.append(nn.Linear(hidden_mlp_sizes[-1], pred_horizon))
        self.init_weights(self.mlp[-1])

    def init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            m.bias.data.fill_(0.0)

    def _trunk_norm_act(self, X, i, n_layers):
        if i < n_layers - 1 or self.mlp:
            if self.use_batch_norms:
                X = self.batch_norms[i](X.permute((1, 2, 0))).permute((2, 0, 1))
            if self.use_layer_norms:
                X = self.layer_norms[i](X)
            X = self.nonlinearity(X)
            X = F.dropout(X, p=self.dropout, training=self.training)
        return X

    def _head(self, X, X_in):
        """X: (batch, N or NT, F). X_in: the raw model input, for the AR skip."""
        if self.task_level == "graph":
            if self.node_readout == "max":
                X = X.max(1)[0]
            elif self.node_readout == "mean":
                X = X.mean(1)
            elif self.node_readout == "sum":
                X = X.sum(1)
            else:
                raise NotImplementedError("Node readout function not implemented")

        if self.task_level == "node" and X.shape[1] > self.N:
            X = self.time_readout(X, self.T, self.N)

        for i, l in enumerate(self.mlp):
            X = l(X)
            if i < len(self.mlp) - 1:
                X = self.nonlinearity(X)
                X = F.dropout(X, p=self.dropout, training=self.training)

        if self.task == "classification":
            return self.logSoftmax(X)

        # X: (batch, nodes, pred_horizon * output_size)
        X = X.reshape(X.shape[0], X.shape[1], self.pred_horizon, -1)
        X = X.permute(0, 2, 1, 3)
        if X.shape[-1] == 1:
            X = X.squeeze(-1)  # (batch, pred_horizon, nodes)

        if self.ar_skip is not None:
            X = X + self._skip(X_in, X.shape[0])

        return X

    def _skip(self, X_in, n_out):
        """Linear map of the current observation x_t to every horizon."""
        # X_in is (batch, N, F) for VNN/STVNN and (batch, N*T, F) for the
        # windowed models; STVNN pads its input, so align on the last n_out rows.
        x_t = X_in[-n_out:, -self.N:, :1]              # (n_out, N, 1)
        skip = self.ar_skip(x_t)                       # (n_out, N, pred_horizon)
        return skip.permute(0, 2, 1)                   # (n_out, pred_horizon, N)


class VNN(_CovNetBase):

    """
    Class for standard VNN and LVNN.
    The parameters vnn_type and R are not used but kept for compatibility.
    """

    def __init__(
                    self, input_size, output_size,
                    hidden_sizes, hidden_mlp_sizes,
                    K, bias, dropout,
                    task,
                    task_level="graph", node_readout="mean",
                    device="cpu", use_batch_norms=False,
                    use_layer_norms=False,
                    vnn_type="standard",
                    T = None,
                    N = None,
                    R = None,
                    pred_horizon=1,
                    time_readout="linear",
                    ar_skip=True,
                ):
        super().__init__()

        self.layer_norms = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        self.gfl = nn.ModuleList()
        self.gfl.append(CovFilter(input_size, hidden_sizes[0], K, bias=bias))
        self.batch_norms.append(nn.BatchNorm1d(hidden_sizes[0]).to(device))
        self.layer_norms.append(nn.LayerNorm(hidden_sizes[0]).to(device))

        if len(hidden_sizes) > 1:
            for l in range(1, len(hidden_sizes)):
                self.gfl.append(CovFilter(hidden_sizes[l-1], hidden_sizes[l], K, bias=bias))
                self.batch_norms.append(nn.BatchNorm1d(hidden_sizes[l]).to(device))
                self.layer_norms.append(nn.LayerNorm(hidden_sizes[l]).to(device))

        self._init_common(hidden_sizes, hidden_mlp_sizes, dropout, task_level,
                          node_readout, device, use_batch_norms, use_layer_norms,
                          task, T, N, pred_horizon, time_readout, ar_skip,
                          needs_time_readout=(vnn_type == "l"))


    def forward(self, X, C):
        X_in = X
        for i, gf in enumerate(self.gfl):
            X = gf(X, C)
            X = self._trunk_norm_act(X, i, len(self.gfl))
        return self._head(X, X_in)



class ExtVNN(_CovNetBase):

    """
    Class for STVNN (vnn_type="st") and KVNN (vnn_type="stationary" /
    "stationary_direct" / "k_svd").

    The two stationary bases build the SAME architecture -- they differ only in
    which factored (A_r, B_r) list compute_covariance hands to forward(), so
    nothing below has to branch on them.
    - R is the temporal window of the STVNN filter, or the number of Kronecker
      terms of the KVNN.
    - T is the size of the spatiotemporal window.
    """

    def __init__(
                    self, input_size, output_size,
                    hidden_sizes, hidden_mlp_sizes,
                    K, bias, dropout,
                    task,
                    task_level="graph", node_readout="mean",
                    device="cpu", use_batch_norms=False,
                    use_layer_norms=False,
                    T=10,
                    vnn_type="stationary",
                    N = None, R=10,
                    pred_horizon=1,
                    time_readout="linear",
                    ar_skip=True,
                ):
        super().__init__()

        if vnn_type not in ("st", "stationary", "stationary_direct",
                            "k_svd"):
            raise NotImplementedError(f"VNN type {vnn_type} not available!")

        self.R = R
        self.vnn_type = vnn_type

        self.layer_norms = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        def make_filter(f_in, f_out):
            if vnn_type == "st":
                return ExtCovFilter(f_in, f_out, K, bias=bias, T=R, vnn_type="st")
            return KronCovFilter(f_in, f_out, K, R=R, T=T, N=N,
                                 bias=bias)

        self.gfl = nn.ModuleList()
        self.gfl.append(make_filter(input_size, hidden_sizes[0]))
        self.batch_norms.append(nn.BatchNorm1d(hidden_sizes[0]).to(device))
        self.layer_norms.append(nn.LayerNorm(hidden_sizes[0]).to(device))

        if len(hidden_sizes) > 1:
            for l in range(1, len(hidden_sizes)):
                self.gfl.append(make_filter(hidden_sizes[l-1], hidden_sizes[l]))
                self.batch_norms.append(nn.BatchNorm1d(hidden_sizes[l]).to(device))
                self.layer_norms.append(nn.LayerNorm(hidden_sizes[l]).to(device))

        self._init_common(hidden_sizes, hidden_mlp_sizes, dropout, task_level,
                          node_readout, device, use_batch_norms, use_layer_norms,
                          task, T, N, pred_horizon, time_readout, ar_skip,
                          needs_time_readout=(vnn_type in (
                              "stationary", "stationary_direct", "k_svd")))


    def forward(self, X, C):
        """
        C is a torch.tensor (the current covariance) for STVNN and a list of
        (A_r, B_r) factored Kronecker pairs for KVNN.
        """
        X_in = X
        for i, gf in enumerate(self.gfl):
            X = gf(X, C)
            X = self._trunk_norm_act(X, i, len(self.gfl))
        return self._head(X, X_in)


class STPCAForecaster(nn.Module):

    """
    Spatiotemporal PCA + a learned readout -- the linear-projection control.

    ARCHITECTURE. 

        x (batch, N*T)  ->  z = V_q^T x  (batch, q)   [fixed]
                        ->  MLP over `hidden_sizes`   [learned]
                        ->  (batch, pred_horizon * N)
                        +  the same AR skip every other family gets

    AXES. `q` is passed as --R (it is the retained dimension, exactly as --R is
    the retained rank for KVNN-LR) so it lands in the output filename and two
    values of q cannot collide on disk. `hidden_sizes` is the readout stack, so
    the grid's width and depth axes apply unchanged. `hidden_mlp_sizes`, K,
    time_readout and lambda_group are accepted and ignored.

    q IS CLAMPED to N*T: asking for more components than the covariance has is a
    configuration error the grid can easily produce at small T, and silently
    returning fewer would make two cells collide.
    """

    def __init__(
                    self, input_size, output_size,
                    hidden_sizes, hidden_mlp_sizes,
                    K, bias, dropout,
                    task,
                    task_level="node", node_readout="mean",
                    device="cpu", use_batch_norms=False,
                    use_layer_norms=False,
                    vnn_type="stpca",
                    T=None,
                    N=None,
                    R=None,
                    pred_horizon=1,
                    time_readout="linear",
                    ar_skip=True,
                ):
        super().__init__()
        self.task = _check_task(task)
        self.T, self.N = T, N
        self.pred_horizon = pred_horizon
        self.dropout = dropout
        self.nonlinearity = nn.LeakyReLU(0.1)
        self.q = max(1, min(int(R or 1), N * T))
        self.register_buffer("V", torch.zeros(N * T, self.q), persistent=False)
        self._have_V = False

        dims = [self.q] + list(hidden_sizes)
        self.mlp = nn.ModuleList()
        for a, b in zip(dims[:-1], dims[1:]):
            self.mlp.append(nn.Linear(a, b))
        self.mlp.append(nn.Linear(dims[-1], pred_horizon * N))
        for m in self.mlp:
            nn.init.xavier_uniform_(m.weight)
            m.bias.data.fill_(0.0)

        self.ar_skip = nn.Linear(1, pred_horizon) if ar_skip else None
        if self.ar_skip is not None:
            with torch.no_grad():
                self.ar_skip.weight.fill_(1.0)
                self.ar_skip.bias.zero_()

    def _set_basis(self, C):
        """Top-q eigenvectors of the (symmetric) spatiotemporal covariance.

        Computed once, from the TRAINING covariance build_operator already
        builds (kvnn/build.py), and
        cached: it does not depend on the batch and re-running eigh every step
        would dominate the run time.
        """
        Cd = C.to_dense() if C.is_sparse else C
        Cd = 0.5 * (Cd + Cd.T)
        w, V = torch.linalg.eigh(Cd.double())
        idx = torch.argsort(w, descending=True)[: self.q]
        self.V = V[:, idx].to(dtype=Cd.dtype, device=Cd.device)
        self._have_V = True

    def forward(self, X, C=None):
        if not self._have_V:
            if C is None:
                raise ValueError("STPCAForecaster needs the covariance on the "
                                 "first forward pass to build its basis")
            self._set_basis(C)
        B = X.shape[0]
        xflat = X[:, :, 0]                               # (batch, N*T)
        Z = xflat @ self.V                               # (batch, q)  FIXED map
        for i, l in enumerate(self.mlp):
            Z = l(Z)
            if i < len(self.mlp) - 1:
                Z = self.nonlinearity(Z)
                Z = F.dropout(Z, p=self.dropout, training=self.training)
        out = Z.reshape(B, self.pred_horizon, self.N)
        if self.ar_skip is not None:
            x_t = X[-B:, -self.N:, :1]                   # (batch, N, 1)
            out = out + self.ar_skip(x_t).permute(0, 2, 1)
        return out


class SeqBaseline(nn.Module):

    """
    Non-covariance sequence baseline: LSTM (default) or Transformer encoder.

    INPUT LAYOUT. Every windowed family receives (batch, N*T, 1) from
    shape_data, flattened TIME-MAJOR: index t*N + n. So the reshape to
    (batch, T, N) below recovers a length-T sequence of N-dimensional
    observations, and X[:, -N:, 0] is x_t, exactly as the rest of the code
    assumes. Getting this backwards would silently transpose space and time,
    which is the one bug in this class that would not raise.

    IGNORED, and accepted only so build_model can stay a single call: K, R,
    node_readout, time_readout, use_batch_norms, use_layer_norms.
    A covariance is never estimated for this family; build_operator returns
    C=None and forward() ignores it.
    """

    def __init__(
                    self, input_size, output_size,
                    hidden_sizes, hidden_mlp_sizes,
                    K, bias, dropout,
                    task,
                    task_level="node", node_readout="mean",
                    device="cpu", use_batch_norms=False,
                    use_layer_norms=False,
                    vnn_type="lstm",
                    T=None,
                    N=None,
                    R=None,
                    pred_horizon=1,
                    time_readout="linear",
                    ar_skip=True,
                    seq_arch="lstm",
                    seq_heads=4,
                ):
        super().__init__()
        self.task = _check_task(task)
        self.T, self.N = T, N
        self.pred_horizon = pred_horizon
        self.dropout = dropout
        self.arch = seq_arch
        self.nonlinearity = nn.LeakyReLU(0.1)

        width = hidden_sizes[0]
        depth = len(hidden_sizes)
        # nn.LSTM applies inter-layer dropout only when depth > 1; passing a
        # nonzero value at depth 1 warns and does nothing.
        inner_drop = dropout if depth > 1 else 0.0

        if seq_arch == "lstm":
            self.trunk = nn.LSTM(N, width, num_layers=depth, batch_first=True,
                                 dropout=inner_drop, bias=bias)
        elif seq_arch == "transformer":
            # nhead must divide the model width; fall back rather than crash on
            # a width the sweep happens to draw.
            nhead = next((h for h in (seq_heads, 4, 2, 1) if width % h == 0), 1)
            self.embed = nn.Linear(N, width)
            self.pos = nn.Parameter(torch.zeros(1, T, width))
            nn.init.normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=width, nhead=nhead, dim_feedforward=2 * width,
                dropout=dropout, batch_first=True, norm_first=True,
                activation="gelu")
            self.trunk = nn.TransformerEncoder(layer, num_layers=depth)
        else:
            raise ValueError(f"unknown seq_arch {seq_arch!r}")

        # Head: same widths as the VNN head, but it emits every (horizon, node)
        # from one pooled state rather than sharing one map across nodes.
        self.mlp = nn.ModuleList()
        dims = [width] + list(hidden_mlp_sizes)
        for a, b in zip(dims[:-1], dims[1:]):
            self.mlp.append(nn.Linear(a, b))
        self.mlp.append(nn.Linear(dims[-1], pred_horizon * N))
        for m in self.mlp:
            nn.init.xavier_uniform_(m.weight)
            m.bias.data.fill_(0.0)

        self.ar_skip = nn.Linear(1, pred_horizon) if ar_skip else None
        if self.ar_skip is not None:
            with torch.no_grad():
                self.ar_skip.weight.fill_(1.0)
                self.ar_skip.bias.zero_()

    def forward(self, X, C=None):
        B = X.shape[0]
        seq = X[:, :, 0].reshape(B, self.T, self.N)         # time-major -> (B, T, N)

        if self.arch == "lstm":
            H, _ = self.trunk(seq)
        else:
            H = self.trunk(self.embed(seq) + self.pos[:, :seq.shape[1]])
        h = H[:, -1, :]                                      # last step, (B, width)

        for i, l in enumerate(self.mlp):
            h = l(h)
            if i < len(self.mlp) - 1:
                h = self.nonlinearity(h)
                h = F.dropout(h, p=self.dropout, training=self.training)

        out = h.reshape(B, self.pred_horizon, self.N)

        if self.ar_skip is not None:
            x_t = X[:, -self.N:, :1]                         # (B, N, 1)
            out = out + self.ar_skip(x_t).permute(0, 2, 1)
        return out
