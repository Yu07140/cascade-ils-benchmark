"""Deterministic integer cost models paired on topology, execution and edge scale."""
import hashlib
import json
import math

import numpy as np


COST_MODELS = ("scalar_comm", "matrix_comm", "trace_derived")


def make_instance(dag, q=4, ccr=.5, mode="independent", seed=0,
                  model="scalar_comm", sigma=.6, trace_provider=None):
    """Return the repository's canonical cost instance (ordered edges, zero diagonal).

    A future trace provider receives (dag, q, ccr, mode, seed, sigma) and must
    return a complete cost instance; trace imputation is deliberately explicit.
    """
    if model not in COST_MODELS or q < 2 or not math.isfinite(ccr) or ccr < 0:
        raise ValueError("invalid model, processor count or CCR")
    if mode not in ("independent", "shared_fast") or not math.isfinite(sigma) or sigma < 0:
        raise ValueError("invalid speed model or dispersion")
    if model == "trace_derived":
        if trace_provider is None:
            raise ValueError("trace_derived requires an explicit runtime/file attribution provider")
        return trace_provider(dag, q, ccr, mode, seed, sigma)
    n = dag["n"]
    edges = sorted(map(tuple, dag["edges"]))
    virtual = set(dag.get("virtual", []))
    physical = np.array([u not in virtual and v not in virtual for u, v in edges], dtype=bool)
    workers = [i for i in range(n) if i not in virtual]
    preimage = ["v6-paired-v1", n, edges, sorted(virtual), mode, seed]
    rng_seed = int(hashlib.sha256(json.dumps(preimage).encode()).hexdigest()[:16], 16)
    rng = np.random.default_rng(rng_seed)
    qmax = max(16, q)
    base = rng.uniform(1, 100, size=(n, 1))
    z = rng.standard_normal((n, qmax))
    if mode == "shared_fast":
        z = (z + rng.standard_normal((1, qmax))) / np.sqrt(2)
    w = np.maximum(1, np.rint(1000*base*np.exp(sigma*z[:, :q]))).astype(np.int64)
    if virtual:
        w[sorted(virtual), :] = 1
    off_diagonal = ~np.eye(q, dtype=bool)
    raw = rng.uniform(.5, 1.5, (len(edges), qmax, qmax))[:, :q, :q].copy()
    raw[:, ~off_diagonal] = 0
    raw[~physical, :, :] = 0
    work = w[workers].mean(axis=1).sum()
    raw_mean = raw[:, off_diagonal].mean(axis=1)
    csum = raw_mean.sum()
    if not csum and ccr:
        raise ValueError("positive CCR requires at least one nonvirtual dependency edge")
    scale = ccr*work/csum if csum else 0.0
    if model == "scalar_comm":
        matrix = np.rint(raw_mean*scale).astype(np.int64)[:, None, None] * off_diagonal
    else:
        matrix = np.rint(raw*scale).astype(np.int64)
    actual_ccr = float(matrix[:, off_diagonal].mean(axis=1).sum()/work) if work else 0.0
    instance = dict(n=n, q=q, edges=[list(e) for e in edges], w=w.tolist(), c=matrix.tolist(),
                    unit="integer_ticks")
    digest = hashlib.sha256(json.dumps(instance, sort_keys=True, separators=(",", ":")).encode())
    return dict(instance, input_sha256=digest.hexdigest(), ccr_target=ccr,
                ccr_actual=actual_ccr, model=model, seed=seed, mode=mode, sigma=sigma)
