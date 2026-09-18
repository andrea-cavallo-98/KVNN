"""Group sparsity over the Kronecker term index r.

The penalty of eq. (10) in the paper,

    g(H) = sum_r ( sum_{k,j,f} h_{krfj}^2 )^{1/2},

is optimised with a PROXIMAL step, not by adding it to the loss. 
"""
import torch


def _group_norm_layers(vnn):
    """Filter layers that expose r-indexed group norms.

    getattr rather than vnn.gfl: the sequence baseline has no filter stack, and
    callers collect group norms unconditionally.
    """
    for gf in getattr(vnn, "gfl", []):
        if hasattr(gf, "group_norms"):
            yield gf


def compute_group_lasso_loss(vnn):
    """g(H), for reporting. Training uses prox_group_l2 instead."""
    total = 0.0
    for gf in _group_norm_layers(vnn):
        total = total + torch.sum(
            torch.sqrt(torch.sum(gf.H ** 2, dim=(0, 1, 2)) + 1e-12))
    return total


def group_norms_per_layer(vnn):
    """Per-layer tensors of group norms, detached."""
    return [gf.group_norms().detach() for gf in _group_norm_layers(vnn)]


def prox_group_l2(vnn, lam, step):
    """Proximal step of lam * sum_r ||H_r||_2: block-wise soft-thresholding.

        H_r  <-  H_r * max(0, 1 - lam * step / ||H_r||_2)

    """
    with torch.no_grad():
        for gf in _group_norm_layers(vnn):
            norms = gf.group_norms()
            scale = torch.clamp(1.0 - lam * step / norms.clamp_min(1e-12),
                                min=0.0)
            gf.H.mul_(scale.view(1, 1, 1, -1))


def prune_kron_blocks(vnn, alpha=0.1):
    """Zero the Kronecker blocks carrying a negligible share of the filter.

    A block is dropped when its group norm is below `alpha` times the MEAN
    group norm. 

    Returns the number of retained blocks per layer.
    """
    retained = []
    with torch.no_grad():
        for gf in _group_norm_layers(vnn):
            norms = gf.group_norms()
            mask = (norms > alpha * norms.mean()).float()
            if mask.sum() == 0:                  # never prune everything
                mask = torch.zeros_like(norms)
                mask[int(torch.argmax(norms))] = 1.0
            gf.H.mul_(mask.view(1, 1, 1, -1))
            retained.append(int(mask.sum()))
    return retained
