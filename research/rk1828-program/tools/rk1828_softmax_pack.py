#!/usr/bin/env python3
"""Pack the scaled-domain softmax operands (r, 2^k) with fp16 guards.

exp(s) = (0.5 + P(r)) * 2^k,   k = rint(s / ln2),  r = s - k*ln2

Two device failure modes were found (results/2026-12-03-layer/README.md rounds 171-178):
  1. 2^k enters the fp16 subnormal region as soon as k < -14; subnormal operands made the
     DPU return 1.0 for the product, silently turning the row sum into the key count.
  2. The packed channel axis must hold the KEY axis; packing a transposed score matrix
     produced 'row sums right, entries wrong', easy to misread as a device fault.

Guards: per-column normalisation of k (largest key -> 2^0) and truncation of entries whose
shifted k is below -14 (dropped mass <= 2^-14 of that column's largest term).
"""
import numpy as np

LN2 = np.float32(np.log(2.0))
MIN_EXP = -14.0
PAD_SCORE = -100.0


def pack_operands(scores, ch):
    """Return (R, Kt, info) for the scaled-domain exp chain; scores are rowmax-subtracted."""
    keys, tokens = scores.shape
    S = np.full((ch, tokens), PAD_SCORE, dtype=np.float32)
    S[:keys, :] = scores
    kk = np.rint(S / LN2)
    R = (S - kk * LN2).astype(np.float32)
    kmax = kk[:keys, :].max(axis=0)
    k2 = kk - kmax[None, :]
    trunc = k2 < MIN_EXP
    Kt = np.where(trunc, 0.0, np.power(2.0, k2)).astype(np.float32)
    real = Kt[:keys]
    nz = real[real > 0]
    info = {
        "truncated_real": int(trunc[:keys].sum()),
        "k_min": float(kk[:keys].min()),
        "k_max": float(kk[:keys].max()),
        "kt_nonzero_min": float(nz.min()) if nz.size else None,
        "kt_max": float(real.max()),
    }
    return R, Kt, info


def check(R, Kt, keys):
    """Raise unless the operands are trustworthy; call before any device run."""
    assert np.isfinite(R).all(), "NaN/Inf in R"
    assert np.abs(R[:keys]).max() <= 0.3470, float(np.abs(R[:keys]).max())
    assert np.isfinite(Kt).all(), "NaN/Inf in Kt"
    real = Kt[:keys]
    nz = real[real > 0]
    assert nz.size == 0 or nz.min() >= 2.0 ** MIN_EXP, "nonzero 2^k below fp16 normal range"
    assert real.max() <= 1.0 + 1e-6, "2^k above 1 after normalisation"


def reference(scores):
    """Softmax of rowmax-subtracted scores, (keys, tokens)."""
    e = np.exp(scores)
    return e / e.sum(axis=0, keepdims=True)
