"""Kronecker coVariance Neural Networks.

Module map:

    covariance.py   the three spatiotemporal covariance estimators -- full,
                    stationary (R = 2T-1 Kronecker terms) and low-rank
    layers.py       the filters: KronCovFilter (KVF) and the baselines'
    models.py       the architectures, all sharing one head, readout and skip
    sparsity.py     the group-sparsity penalty and its proximal step
    data.py         loading, differencing, windowing and the chronological split
    train.py        one training loop, shared by every family, plus metrics
    build.py        config dict -> (model, operator)

See ../README.md for how to reproduce each experiment in the paper.
"""
