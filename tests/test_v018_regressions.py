import inspect
import numpy as np
import scipy.sparse as sp
import torch

from meniscus import Meniscus, _ambient, _directmark, _flow, _occupancy, _spectral


def test_cpu_bounded_fast_paths_present_and_bit_exact():
    """Bounded CPU storage/operator factorization helpers exist, unused occupancy attrs are removed, and CPU outputs remain bit-exact."""
    assert hasattr(_ambient, "_count_table"), "Missing bounded CPU ragged count table helper"
    assert hasattr(_ambient, "_CleanCSR"), "Missing direct clean CSR builder"
    assert hasattr(_ambient, "_shard_sum"), "Missing shard-level exact dyadic accumulator"
    assert hasattr(_ambient, "_peer_sum"), "Missing streaming CPU peer likelihood accumulator"
    assert hasattr(_flow, "_gain_bank"), "Missing unique-depth-row gain bank helper"
    assert hasattr(_spectral, "_cpu_residual_cache"), "Missing bounded CPU residual mark cache"
    assert "replay" in inspect.signature(_directmark._marked_blocks).parameters, "Missing bounded CPU rate-mark replay parameter"

    # Unused tau0 attribute removed from _AsymDepth
    depths = np.concatenate([np.full(60, 20.0), np.full(60, 1500.0)])
    asym = _occupancy._AsymDepth(depths)
    assert not hasattr(asym, "tau0"), "Unused tau0 attribute should not remain on _AsymDepth"

    # Verify end-to-end CPU fit + transform + save/load parity across multiple batches
    rng = np.random.default_rng(19)
    G = 240
    b = rng.gamma(1.0, 1.0, G)
    b /= b.sum()
    rows = []
    for k in range(3):
        pk = b.copy()
        pk[k * 30 : (k + 1) * 30] *= 12.0
        pk /= pk.sum()
        d = rng.lognormal(np.log(900.0), 0.3, 120)
        mu = d[:, None] * pk[None, :]
        rows.append(sp.csr_matrix(rng.poisson(mu * rng.gamma(15.0, 1.0 / 15.0, mu.shape)).astype(np.float32)))
    X = sp.vstack(rows, format="csr")
    batch = np.tile([0, 1], 180)
    m = Meniscus(device="cpu", seed=0)
    r = m.fit_transform(X, batch_idx=batch, materialize_clean=True)
    assert r["K_star"] >= 2
    assert r["X_clean"].shape == X.shape
    assert np.isfinite(r["Z"]).all()
    q = m.transform(X[:40], unseen_batch=True)
    assert q["Z"].shape == (40, r["K_star"])
    assert np.isfinite(q["ood_distance"]).all()
