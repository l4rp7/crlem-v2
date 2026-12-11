#!/usr/bin/env python3
"""
CRLEM-v2 Deep Lattice Geometry & Anisotropy Investigation (E8 vs Z^8 Pareto)
=============================================================================
Pure NumPy / SciPy / Matplotlib CPU scientific investigation (runtime < 105s).

Experiments:
  0. Exact mathematical verification:
     - Fast O(1) vectorized exact top-6 E8 & Z^8 decoders vs brute-force 3^8 search
     - Exact equivalence of BLAS-fused SRHT operator vs chunked float32 FWHT
     - Analytical verification of Hadamard-Root Resonance threshold alpha* = 3/sqrt(2)
     - Audit of v0.2 heuristic 3-probe E8 miss rate vs exact global top-3 E8
  1. Uniform S^7 Sphere-Shell Geometry across alpha in
     {1.0, 1.414, 1.732, 2.0, 2.45, 2.83, 3.46, 4.0}: occupied cells,
     Shannon entropy H, effective cells 2^H, max-cell concentration,
     quantization MSE E[||v - Q(v)||^2], angular cosine, and shell norm^2 breakdown.
  2. Single-SRHT vs Double-SRHT vs Zero-Drift Warmup-Frozen Mean-Centering,
     Soft-Whitening (outlier-only damping), and Hard-Whitening (N=25,000, d=896->1024)
     across 4 regimes: Isotropic, Moderate (a=0.7, 10x), Severe (a=1.2, 20x),
     and LLM-Cone (shared mean cone cos~0.75 + 15x attention-sink channels).
  3. Exact Global Top-P E8 Probes (P=1,2,3,4,6) vs Heuristic 3-Probe E8 vs
     Exact Top-P Z^8, PLUS Fair Recall@8 vs Avg-Candidates & Max-Bucket-Load
     Pareto Frontier sweeping alpha across {1.414..3.46} with matched-candidate deltas.
  4. Hard Near-Collision (10 distractors/target at cos in [0.90, 0.96]) +
     5 Sequential Key-Overwrites Stress Test at N=50,000 base episodes.

Outputs:
  - e8_vs_z8_pareto_receipt.json
  - e8_vs_z8_pareto.png (300-DPI 2x2 publication-grade figure)
"""

import itertools
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Global constants matching CRLEM-v2 architecture
# ---------------------------------------------------------------------------
SEED = 20261211
D_MODEL = 896
D_PAD = 1024
B_BANDS = 8
KEY_DIM = 64
NUM_BUCKETS = 1 << 16  # 65,536 buckets/band
BUCKET_MASK = NUM_BUCKETS - 1
PROBE_CAP = 48

OUT_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Chunked Float32 FWHT, Exact Fused SRHT Operators, and SplitMix64 Hashing
# ---------------------------------------------------------------------------
def fwht_f32_chunked(x: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
    """L3-cache-friendly float32 normalized Sylvester FWHT along last axis."""
    N, D = x.shape
    out = np.empty((N, D), dtype=np.float32)
    scale = np.float32(D ** -0.5)
    for s in range(0, N, chunk_size):
        h = np.array(x[s : s + chunk_size], dtype=np.float32, copy=True)
        step = 1
        while step < D:
            h = h.reshape(-1, D // (2 * step), 2, step)
            a = h[..., 0, :].copy()
            b = h[..., 1, :]
            h[..., 0, :] = a + b
            h[..., 1, :] = a - b
            step *= 2
        out[s : s + chunk_size] = h.reshape(-1, D) * scale
    return out


def build_fused_srht_matrices(
    signs1: np.ndarray, signs2: np.ndarray, perm: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct exact (D_MODEL, KEY_DIM) float32 matrices representing:
      - M_single: (H D_1 pad(x))[:, perm]
      - M_double: (H D_2 H D_1 pad(x))[:, perm]
    Verified identical to fwht_f32_chunked up to float32 rounding (~2e-6).
    """
    E_sel = np.zeros((KEY_DIM, D_PAD), dtype=np.float32)
    E_sel[np.arange(KEY_DIM), perm] = 1.0
    H_S = fwht_f32_chunked(E_sel)
    M_single = (H_S[:, :D_MODEL] * signs1[None, :D_MODEL]).T.copy()
    H2_S = fwht_f32_chunked(H_S * signs2[None, :])
    M_double = (H2_S[:, :D_MODEL] * signs1[None, :D_MODEL]).T.copy()
    return M_single, M_double


def hash_points_u64(q: np.ndarray) -> np.ndarray:
    """Bijective 2q in Z^8 -> 64-bit SplitMix64 -> bucket ID in [0, NUM_BUCKETS)."""
    q2 = np.clip(np.rint(q * 2.0).astype(np.int64), -63, 63) + 64
    shifts = np.arange(0, 64, 8, dtype=np.uint64)
    packed = np.sum(q2.astype(np.uint64) << shifts, axis=-1)
    h = packed
    h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    h = h ^ (h >> np.uint64(31))
    return (h & np.uint64(BUCKET_MASK)).astype(np.int32)


# ---------------------------------------------------------------------------
# Exact Lattice Quantizers: Fast P=1 (float32), Heuristic 3P-E8, Exact Top-P
# ---------------------------------------------------------------------------
def _build_flip_masks():
    even_m = [
        [1.0 if i in c else 0.0 for i in range(8)]
        for k in (0, 2, 4)
        for c in itertools.combinations(range(6), k)
    ]
    odd_m = [
        [1.0 if i in c else 0.0 for i in range(8)]
        for k in (1, 3, 5)
        for c in itertools.combinations(range(6), k)
    ]
    z8_m = [
        [1.0 if i in c else 0.0 for i in range(8)]
        for k in (0, 1, 2, 3)
        for c in itertools.combinations(range(6), k)
    ]
    return (
        np.array(even_m, dtype=np.float64),
        np.array(odd_m, dtype=np.float64),
        np.array(z8_m, dtype=np.float64),
    )


EVEN_MASKS, ODD_MASKS, Z8_MASKS = _build_flip_masks()


def nearest_e8_1probe(v: np.ndarray) -> np.ndarray:
    """Exact O(1) nearest E8 lattice point (P=1) supporting float32/float64."""
    dtype = v.dtype
    half = dtype.type(0.5)
    one = dtype.type(1.0)
    neg_one = dtype.type(-1.0)

    def d8_1(y: np.ndarray) -> np.ndarray:
        r = np.rint(y)
        d = y - r
        odd = (np.sum(r.astype(np.int32), axis=-1) & 1) == 1
        if np.any(odd):
            d_odd = d[odd]
            idx = np.argmax(np.abs(d_odd), axis=-1)
            rows = np.arange(d_odd.shape[0])
            step = np.where(d_odd[rows, idx] >= 0.0, one, neg_one)
            r_odd = r[odd]
            r_odd[rows, idx] += step
            r[odd] = r_odd
        return r

    c0 = d8_1(v)
    c1 = d8_1(v - half) + half
    d0 = np.sum((v - c0) ** 2, axis=-1)
    d1 = np.sum((v - c1) ** 2, axis=-1)
    return np.where((d0 <= d1)[:, None], c0, c1)


def heuristic_e8_3probe(v: np.ndarray) -> np.ndarray:
    """CRLEM-v2 v0.2 heuristic 3-probe rule: [best E8, alt coset #1, same coset #2]."""
    def d8_top2(y: np.ndarray):
        r = np.rint(y)
        delta = y - r
        step = np.where(delta >= 0.0, 1.0, -1.0)
        order = np.argsort(-np.abs(delta), axis=1)
        i0, i1 = order[:, 0], order[:, 1]
        odd = (np.sum(r.astype(np.int64), axis=1) & 1) == 1
        even = ~odd
        first = r.copy()
        first[odd, i0[odd]] += step[odd, i0[odd]]
        second = r.copy()
        second[even, i0[even]] += step[even, i0[even]]
        second[even, i1[even]] += step[even, i1[even]]
        second[odd, i1[odd]] += step[odd, i1[odd]]
        return first, second

    c0_1, c0_2 = d8_top2(v)
    c1_1s, c1_2s = d8_top2(v - 0.5)
    c1_1, c1_2 = c1_1s + 0.5, c1_2s + 0.5
    d0 = np.sum((v - c0_1) ** 2, axis=1)
    d1 = np.sum((v - c1_1) ** 2, axis=1)
    use0 = (d0 <= d1)[:, None]
    p0 = np.where(use0, c0_1, c1_1)
    p1 = np.where(use0, c1_1, c0_1)
    p2 = np.where(use0, c0_2, c1_2)
    return np.stack([p0, p1, p2], axis=1)


def exact_d8_topP(y: np.ndarray, P: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    """Provably exact global top-P nearest D8 points for P <= 6."""
    N = y.shape[0]
    r = np.rint(y)
    delta = y - r
    step = np.where(delta >= 0.0, 1.0, -1.0)
    c = 1.0 - 2.0 * np.abs(delta)
    order = np.argsort(c, axis=1)
    cs_all = np.take_along_axis(c, order, axis=1)
    base_d2 = np.sum(delta ** 2, axis=1)
    odd = (np.sum(r.astype(np.int64), axis=1) & 1) == 1

    pts = np.empty((N, P, 8), dtype=np.float64)
    d2_out = np.empty((N, P), dtype=np.float64)
    for is_odd, masks in ((False, EVEN_MASKS), (True, ODD_MASKS)):
        idx = np.where(odd == is_odd)[0]
        if idx.size == 0:
            continue
        costs = cs_all[idx] @ masks.T
        ti = np.argpartition(costs, kth=P - 1, axis=1)[:, :P]
        tc = np.take_along_axis(costs, ti, axis=1)
        sp = np.argsort(tc, axis=1)
        ti = np.take_along_axis(ti, sp, axis=1)
        tc = np.take_along_axis(tc, sp, axis=1)
        inv = np.argsort(order[idx], axis=1)
        om = np.take_along_axis(masks[ti], inv[:, None, :], axis=2)
        pts[idx] = r[idx, None, :] + om * step[idx, None, :]
        d2_out[idx] = base_d2[idx, None] + tc
    return pts, d2_out


def exact_e8_topP(x: np.ndarray, P: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    """Provably exact global top-P nearest E8 points for P <= 6."""
    p0, d0 = exact_d8_topP(x, P)
    p1s, d1 = exact_d8_topP(x - 0.5, P)
    p1 = p1s + 0.5
    ap = np.concatenate([p0, p1], axis=1)
    ad = np.concatenate([d0, d1], axis=1)
    op = np.argsort(ad, axis=1)[:, :P]
    rows = np.arange(x.shape[0])[:, None]
    return ap[rows, op], ad[rows, op]


def exact_z8_topP(x: np.ndarray, P: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    """Provably exact global top-P nearest Z^8 points for P <= 6."""
    r = np.rint(x)
    delta = x - r
    step = np.where(delta >= 0.0, 1.0, -1.0)
    c = 1.0 - 2.0 * np.abs(delta)
    order = np.argsort(c, axis=1)
    cs = np.take_along_axis(c, order, axis=1)
    costs = cs @ Z8_MASKS.T
    ti = np.argpartition(costs, kth=P - 1, axis=1)[:, :P]
    tc = np.take_along_axis(costs, ti, axis=1)
    sp = np.argsort(tc, axis=1)
    ti = np.take_along_axis(ti, sp, axis=1)
    tc = np.take_along_axis(tc, sp, axis=1)
    inv = np.argsort(order, axis=1)
    om = np.take_along_axis(Z8_MASKS[ti], inv[:, None, :], axis=2)
    pts = r[:, None, :] + om * step[:, None, :]
    d2 = np.sum(delta ** 2, axis=1, keepdims=True) + tc
    return pts, d2


# ---------------------------------------------------------------------------
# Exp 0: Mathematical Self-Verification
# ---------------------------------------------------------------------------
def verify_math_invariants(rng: np.random.Generator, signs1, signs2, perm, M_single, M_double) -> Dict:
    X = rng.standard_normal((1000, 8))
    X = 2.0 * X / np.linalg.norm(X, axis=1, keepdims=True)
    offs = np.array(list(itertools.product((-1.0, 0.0, 1.0), repeat=8)), dtype=np.float64)
    sums = np.sum(offs.astype(np.int64), axis=1)
    even_offs, odd_offs = offs[(sums & 1) == 0], offs[(sums & 1) == 1]

    def bf_d8(y, P=6):
        r = np.rint(y)
        odd = (np.sum(r.astype(np.int64), axis=1) & 1) == 1
        out_d = np.empty((len(y), P))
        for is_odd, tbl in ((False, even_offs), (True, odd_offs)):
            idx = np.where(odd == is_odd)[0]
            delta = y[idx] - r[idx]
            dsq = (
                np.sum(delta ** 2, axis=1, keepdims=True)
                + np.sum(tbl ** 2, axis=1)[None, :]
                - 2.0 * (delta @ tbl.T)
            )
            out_d[idx] = np.sort(dsq, axis=1)[:, :P]
        return out_d

    def bf_z8(y, P=6):
        r = np.rint(y)
        delta = y - r
        dsq = (
            np.sum(delta ** 2, axis=1, keepdims=True)
            + np.sum(offs ** 2, axis=1)[None, :]
            - 2.0 * (delta @ offs.T)
        )
        return np.sort(dsq, axis=1)[:, :P]

    _, d_e8 = exact_e8_topP(X, P=6)
    d_e8_bf = np.sort(np.concatenate([bf_d8(X, 6), bf_d8(X - 0.5, 6)], axis=1), axis=1)[:, :6]
    e8_err = float(np.max(np.abs(d_e8 - d_e8_bf)))
    assert e8_err < 1e-12

    _, d_z8 = exact_z8_topP(X, P=6)
    d_z8_bf = bf_z8(X, 6)
    z8_err = float(np.max(np.abs(d_z8 - d_z8_bf)))
    assert z8_err < 1e-12

    p1_fast = nearest_e8_1probe(X)
    p1_err = float(np.max(np.abs(np.sum((X - p1_fast) ** 2, axis=1) - d_e8[:, 0])))
    assert p1_err < 1e-12

    Xt = rng.standard_normal((128, D_MODEL)).astype(np.float32)
    pad = np.pad(Xt, ((0, 0), (0, D_PAD - D_MODEL)))
    y1_fwht = fwht_f32_chunked(pad * signs1[None, :])[:, perm]
    y2_fwht = fwht_f32_chunked(fwht_f32_chunked(pad * signs1[None, :]) * signs2[None, :])[:, perm]
    srht1_err = float(np.max(np.abs(y1_fwht - Xt @ M_single)))
    srht2_err = float(np.max(np.abs(y2_fwht - Xt @ M_double)))
    assert srht1_err < 1e-5 and srht2_err < 1e-5

    U10 = rng.standard_normal((10_000, 8))
    U10 /= np.linalg.norm(U10, axis=1, keepdims=True)
    heur_stats = {}
    for a in (2.0, 2.45):
        Va = U10 * a
        _, d_ex3 = exact_e8_topP(Va, P=3)
        h3 = heuristic_e8_3probe(Va)
        d_h3 = np.sort(np.sum((h3 - Va[:, None, :]) ** 2, axis=-1), axis=1)
        miss = np.any(np.abs(d_h3 - d_ex3) > 1e-9, axis=1)
        heur_stats[f"alpha_{a}"] = {
            "heuristic_miss_global_top3_pct": round(100.0 * float(miss.mean()), 2),
            "mean_d2_probe3_exact": round(float(d_ex3[:, 2].mean()), 5),
            "mean_d2_probe3_heur": round(float(d_h3[:, 2].mean()), 5),
        }

    # Verify critical Hadamard-Root Resonance radius alpha_crit = 3 / sqrt(2) = 2.12132034
    u_diag = np.full((1, 8), 1.0 / math.sqrt(8.0), dtype=np.float64)
    n2_below = int(round(float(np.sum(nearest_e8_1probe(u_diag * 2.12)[0] ** 2))))
    n2_above = int(round(float(np.sum(nearest_e8_1probe(u_diag * 2.13)[0] ** 2))))
    assert n2_below == 2 and n2_above == 8

    return {
        "exact_e8_top6_max_d2_err": e8_err,
        "exact_z8_top6_max_d2_err": z8_err,
        "nearest_e8_1probe_max_d2_err": p1_err,
        "fused_single_srht_max_err": srht1_err,
        "fused_double_srht_max_err": srht2_err,
        "hadamard_root_crit_alpha": round(3.0 / math.sqrt(2.0), 6),
        "hadamard_diag_norm2_at_2.12": n2_below,
        "hadamard_diag_norm2_at_2.13": n2_above,
        "heuristic_3probe_audit": heur_stats,
    }


# ---------------------------------------------------------------------------
# Exp 1: Sphere-Shell Geometry Diagnostics on S^7
# ---------------------------------------------------------------------------
def run_exp1_sphere_geometry(rng: np.random.Generator) -> List[Dict]:
    N = 100_000
    U = rng.standard_normal((N, 8))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    alphas = [1.0, 1.414, 1.732, 2.0, 2.45, 2.83, 3.46, 4.0]
    rows = []
    for a in alphas:
        V = U * a
        qe = nearest_e8_1probe(V)
        qz = np.rint(V)

        _, ce = np.unique(np.rint(qe * 2.0).astype(np.int16), axis=0, return_counts=True)
        _, cz = np.unique(qz.astype(np.int16), axis=0, return_counts=True)
        pe = ce / float(N)
        pz = cz / float(N)
        he = float(-np.sum(pe * np.log2(pe)))
        hz = float(-np.sum(pz * np.log2(pz)))

        mse_e = float(np.mean(np.sum((V - qe) ** 2, axis=1)))
        mse_z = float(np.mean(np.sum((V - qz) ** 2, axis=1)))

        cos_e = float(np.mean(np.sum(U * qe, axis=1) / np.maximum(np.linalg.norm(qe, axis=1), 1e-12)))
        cos_z = float(np.mean(np.sum(U * qz, axis=1) / np.maximum(np.linalg.norm(qz, axis=1), 1e-12)))

        n2_e = np.rint(np.sum(qe ** 2, axis=1)).astype(np.int32)
        root_frac = float(np.mean(n2_e == 2))
        n2_vals, n2_cnts = np.unique(n2_e, return_counts=True)
        shell_dist = {str(int(k)): round(100.0 * float(c) / N, 2) for k, c in zip(n2_vals, n2_cnts)}

        rows.append(
            {
                "alpha": a,
                "e8_unique_cells": int(len(ce)),
                "z8_unique_cells": int(len(cz)),
                "e8_entropy_bits": round(he, 3),
                "z8_entropy_bits": round(hz, 3),
                "e8_eff_cells_2H": round(2.0 ** he, 1),
                "z8_eff_cells_2H": round(2.0 ** hz, 1),
                "e8_mse": round(mse_e, 5),
                "z8_mse": round(mse_z, 5),
                "mse_reduction_pct": round(100.0 * (1.0 - mse_e / mse_z), 2),
                "e8_angular_cos": round(cos_e, 5),
                "z8_angular_cos": round(cos_z, 5),
                "e8_max_cell_pct": round(100.0 * float(pe.max()), 4),
                "z8_max_cell_pct": round(100.0 * float(pz.max()), 4),
                "e8_root_shell_n2_eq_2_pct": round(100.0 * root_frac, 3),
                "e8_shell_norm2_pct": shell_dist,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Consistent Data Generators & Zero-Drift Preprocessors
# ---------------------------------------------------------------------------
# Fixed outlier channel indices (excluding col 0..4 to prevent degenerate rank-1 collapse
# across seeds while preserving heavy 5% outlier channels matching realistic LLM layers).
_OUTLIER_RNG = np.random.default_rng(20261210)
OUTLIER_COLS_5PCT = _OUTLIER_RNG.choice(np.arange(5, D_MODEL), size=max(1, int(0.05 * D_MODEL)), replace=False)
SINK_COLS_6 = _OUTLIER_RNG.choice(np.arange(5, D_MODEL), size=6, replace=False)


def apply_llm_cone(
    sem: np.ndarray, mean_dir: np.ndarray, sink_bias: np.ndarray, sink_std: float, rng: np.random.Generator
) -> np.ndarray:
    raw = sem + np.float32(1.45) * mean_dir
    raw[:, SINK_COLS_6] += sink_bias + rng.standard_normal((sem.shape[0], len(SINK_COLS_6)), dtype=np.float32) * np.float32(sink_std)
    return raw / np.sqrt(np.mean(raw ** 2, axis=1, keepdims=True) + 1e-6)


def generate_corpus(
    rng: np.random.Generator,
    n_episodes: int,
    n_queries: int,
    regime: str,
    query_noise_std: float = 0.28,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if regime == "Isotropic (a=0.0)":
        alpha_s, out_m, cone_mode = 0.0, 1.0, False
    elif regime == "Moderate Anisotropy (a=0.7, 10x)":
        alpha_s, out_m, cone_mode = 0.7, 10.0, False
    elif regime == "Severe Anisotropy (a=1.2, 20x)":
        alpha_s, out_m, cone_mode = 1.2, 20.0, False
    elif regime == "LLM-Cone (cos~0.75 + 15x sink)":
        alpha_s, out_m, cone_mode = 0.7, 15.0, True
    else:
        raise ValueError(regime)

    spec = (np.arange(1, D_MODEL + 1, dtype=np.float32) ** (-alpha_s))
    spec /= np.sqrt(np.mean(spec ** 2))
    sem = rng.standard_normal((n_episodes, D_MODEL), dtype=np.float32) * spec[None, :]
    q_targets = rng.choice(n_episodes, size=n_queries, replace=False)

    noise = rng.standard_normal((n_queries, D_MODEL), dtype=np.float32) * spec[None, :]
    noise /= np.sqrt(np.mean(noise ** 2, axis=1, keepdims=True) + 1e-6)

    if cone_mode:
        sem_h = sem / np.sqrt(np.mean(sem ** 2, axis=1, keepdims=True) + 1e-6)
        sem_q = sem_h[q_targets] + np.float32(query_noise_std) * noise
        mean_dir = rng.standard_normal((1, D_MODEL), dtype=np.float32)
        mean_dir /= np.sqrt(np.mean(mean_dir ** 2))
        sink_bias = rng.choice([-1.0, 1.0], size=(1, len(SINK_COLS_6))).astype(np.float32) * np.float32(out_m)
        H = apply_llm_cone(sem_h, mean_dir, sink_bias, out_m * 0.15, rng)
        Q = apply_llm_cone(sem_q, mean_dir, sink_bias, out_m * 0.15, rng)
    else:
        raw = sem
        if out_m > 1.0:
            raw[:, OUTLIER_COLS_5PCT] *= np.float32(out_m)
        H = raw / np.sqrt(np.mean(raw ** 2, axis=1, keepdims=True) + 1e-6)
        Q = H[q_targets] + np.float32(query_noise_std) * noise
        Q /= np.sqrt(np.mean(Q ** 2, axis=1, keepdims=True) + 1e-6)
    return H, Q, q_targets


def preprocess_and_project(
    H: np.ndarray,
    Q: np.ndarray,
    M_single: np.ndarray,
    M_double: np.ndarray,
    perm: np.ndarray,
    mode: str,
    warmup_n: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Zero-drift preprocessors (warmup stats frozen after first 512 episodes):
      - No-SRHT
      - Single-SRHT: H D_1 pad(x)
      - Double-SRHT: H D_2 H D_1 pad(x)
      - MeanCenter512+Double-SRHT: (x - mu) -> Double-SRHT
      - SoftWhiten512+Double-SRHT: (x - mu) / max(sd, rms_sd) -> Double-SRHT (outlier-only damping)
      - HardWhiten512+Double-SRHT: (x - mu) / (sd + 1e-3) -> Double-SRHT
    """
    Xh, Xq = H, Q
    if mode.startswith(("MeanCenter512", "SoftWhiten512", "HardWhiten512")):
        cal = H[:warmup_n].astype(np.float64)
        mu = cal.mean(axis=0, keepdims=True).astype(np.float32)
        sd = cal.std(axis=0, keepdims=True).astype(np.float32)
        if mode.startswith("MeanCenter512"):
            Xh = H - mu
            Xq = Q - mu
        elif mode.startswith("SoftWhiten512"):
            tau = np.float32(np.sqrt(np.mean(sd ** 2)))
            denom = np.maximum(sd, tau)
            Xh = (H - mu) / denom
            Xq = (Q - mu) / denom
        else:
            denom = sd + np.float32(1e-3)
            Xh = (H - mu) / denom
            Xq = (Q - mu) / denom
        Xh /= np.sqrt(np.mean(Xh ** 2, axis=1, keepdims=True) + 1e-6)
        Xq /= np.sqrt(np.mean(Xq ** 2, axis=1, keepdims=True) + 1e-6)

    def _proj(X: np.ndarray) -> np.ndarray:
        if mode == "No-SRHT":
            padded = np.pad(X, ((0, 0), (0, D_PAD - D_MODEL)))
            y = padded[:, perm]
        elif "Single-SRHT" in mode:
            y = X @ M_single
        elif "Double-SRHT" in mode:
            y = X @ M_double
        else:
            raise ValueError(mode)
        u = y.reshape(-1, B_BANDS, 8)
        return u / (np.linalg.norm(u, axis=-1, keepdims=True) + 1e-6)

    return _proj(Xh), _proj(Xq)


# ---------------------------------------------------------------------------
# Fast CSR Index & Multi-Probe Evaluator
# ---------------------------------------------------------------------------
class FastCSRIndex:
    def __init__(self, ub_h: np.ndarray, alpha: float, lattice: str):
        N, B, _ = ub_h.shape
        self.N = N
        self.B = B
        self.alpha = alpha
        self.lattice = lattice

        vh = ub_h.reshape(N * B, 8).astype(np.float32) * np.float32(alpha)
        ph = nearest_e8_1probe(vh) if lattice == "E8" else np.rint(vh)
        bh = hash_points_u64(ph).reshape(N, B)

        self.offsets = np.zeros((B, NUM_BUCKETS + 1), dtype=np.int32)
        self.postings = np.empty((B, N), dtype=np.int32)
        max_loads = []
        p99_loads = []
        entropies = []
        uniq_counts = []
        hot_norm2 = -1
        hot_load = -1

        ph_3d = ph.reshape(N, B, 8)
        for b in range(B):
            order = np.argsort(bh[:, b], kind="mergesort")
            self.postings[b] = order.astype(np.int32)
            cnt = np.bincount(bh[:, b], minlength=NUM_BUCKETS).astype(np.int32)
            self.offsets[b, 1:] = np.cumsum(cnt)
            nz = cnt[cnt > 0]
            p = nz / float(N)
            entropies.append(float(-np.sum(p * np.log2(p))))
            uniq_counts.append(int(nz.size))
            ml = int(cnt.max())
            max_loads.append(ml)
            p99_loads.append(float(np.percentile(nz, 99)))
            if ml > hot_load:
                hot_load = ml
                hot_bid = int(cnt.argmax())
                first_ep = int(self.postings[b, self.offsets[b, hot_bid]])
                hot_norm2 = int(round(float(np.sum(ph_3d[first_ep, b] ** 2))))

        self.max_bucket_load = int(max(max_loads))
        self.p99_bucket_load = round(float(np.mean(p99_loads)), 1)
        self.entropy_bits = round(float(np.mean(entropies)), 3)
        self.avg_unique_buckets = round(float(np.mean(uniq_counts)), 1)
        self.hot_cell_norm2 = hot_norm2
        self.rerank_h = np.clip(np.rint(ub_h.reshape(N, KEY_DIM) * 127.0), -127, 127).astype(np.int8)

    def query(
        self,
        ub_q: np.ndarray,
        q_targets: np.ndarray,
        P: int = 3,
        heuristic: bool = False,
        probe_cap: int = PROBE_CAP,
        version_superseded: np.ndarray = None,
        current_version: int = 1,
    ) -> Dict:
        Q, B, _ = ub_q.shape
        vq = ub_q.reshape(Q * B, 8).astype(np.float64) * self.alpha
        if self.lattice == "E8":
            if heuristic:
                assert P == 3
                pq = heuristic_e8_3probe(vq)
            elif P == 1:
                pq = nearest_e8_1probe(vq)[:, None, :]
            else:
                pq, _ = exact_e8_topP(vq, P=P)
        else:
            if P == 1:
                pq = np.rint(vq)[:, None, :]
            else:
                pq, _ = exact_z8_topP(vq, P=P)

        bq = hash_points_u64(pq).reshape(Q, B, P)
        rq = np.clip(np.rint(ub_q.reshape(Q, KEY_DIM) * 127.0), -127, 127).astype(np.int8)

        hits1, hits8 = 0, 0
        cand_counts = []
        clipped_probes = 0
        total_probes = Q * B * P
        top1_ids = np.full(Q, -1, dtype=np.int32)

        for qi in range(Q):
            cl = []
            for b in range(B):
                for pi in range(P):
                    bid = int(bq[qi, b, pi])
                    lo = int(self.offsets[b, bid])
                    full_hi = int(self.offsets[b, bid + 1])
                    if full_hi - lo > probe_cap:
                        clipped_probes += 1
                    hi = min(lo + probe_cap, full_hi)
                    if hi > lo:
                        cl.append(self.postings[b, lo:hi])
            if not cl:
                cand_counts.append(0)
                continue
            cands = np.unique(np.concatenate(cl))
            if version_superseded is not None:
                cands = cands[version_superseded[cands] > current_version]
                if cands.size == 0:
                    cand_counts.append(0)
                    continue
            cand_counts.append(int(cands.size))
            sc = self.rerank_h[cands].astype(np.float32) @ rq[qi].astype(np.float32)
            top8 = cands[np.argsort(-sc)[:8]]
            top1_ids[qi] = int(top8[0])
            t = int(q_targets[qi])
            if top8[0] == t:
                hits1 += 1
            if t in top8:
                hits8 += 1

        return {
            "recall_at_1": round(100.0 * hits1 / Q, 2),
            "recall_at_8": round(100.0 * hits8 / Q, 2),
            "avg_cands": round(float(np.mean(cand_counts)), 1),
            "max_bucket_load": self.max_bucket_load,
            "p99_bucket_load": self.p99_bucket_load,
            "entropy_bits": self.entropy_bits,
            "avg_unique_buckets": self.avg_unique_buckets,
            "hot_cell_norm2": self.hot_cell_norm2,
            "probe_clip_pct": round(100.0 * clipped_probes / total_probes, 2),
            "top1_ids": top1_ids,
        }


# ---------------------------------------------------------------------------
# Exp 2: SRHT vs Double-SRHT vs Warmup-Frozen MeanCenter / SoftWhiten / HardWhiten
# ---------------------------------------------------------------------------
def run_exp2_preprocessing(rng: np.random.Generator, M_single, M_double, perm) -> List[Dict]:
    N, Q = 25_000, 400
    regimes = [
        "Isotropic (a=0.0)",
        "Moderate Anisotropy (a=0.7, 10x)",
        "Severe Anisotropy (a=1.2, 20x)",
        "LLM-Cone (cos~0.75 + 15x sink)",
    ]
    modes = [
        "No-SRHT",
        "Single-SRHT",
        "Double-SRHT",
        "MeanCenter512+Double-SRHT",
        "SoftWhiten512+Double-SRHT",
        "HardWhiten512+Double-SRHT",
    ]
    rows = []
    for reg in regimes:
        H, Qv, qt = generate_corpus(rng, N, Q, reg, query_noise_std=0.28)
        for mode in modes:
            ub_h, ub_q = preprocess_and_project(H, Qv, M_single, M_double, perm, mode)
            idx_e8 = FastCSRIndex(ub_h, alpha=2.0, lattice="E8")
            idx_z8 = FastCSRIndex(ub_h, alpha=2.0, lattice="Z8")
            r_e8h = idx_e8.query(ub_q, qt, P=3, heuristic=True)
            r_e8x = idx_e8.query(ub_q, qt, P=3, heuristic=False)
            r_z8x = idx_z8.query(ub_q, qt, P=3, heuristic=False)
            for label, r in [
                ("E8-Heur-3P", r_e8h),
                ("E8-Exact-3P", r_e8x),
                ("Z8-Exact-3P", r_z8x),
            ]:
                rows.append(
                    {
                        "regime": reg,
                        "preproc": mode,
                        "quantizer": label,
                        "alpha": 2.0,
                        **{k: v for k, v in r.items() if k != "top1_ids"},
                    }
                )
    return rows


# ---------------------------------------------------------------------------
# Exp 3: Exact Top-P Probes (P=1,2,3,4,6) & Fair Pareto Frontier (Sweeping alpha)
# ---------------------------------------------------------------------------
def _interp_pareto_delta(e8_pts: List[Dict], z8_pts: List[Dict], target_cands: List[float]) -> Dict:
    # Restrict to alpha >= 1.732 monotonic branch for clean candidate interpolation
    e8_s = sorted([r for r in e8_pts if r["alpha"] >= 1.732], key=lambda r: r["avg_cands"])
    z8_s = sorted([r for r in z8_pts if r["alpha"] >= 1.732], key=lambda r: r["avg_cands"])
    ex = np.array([r["avg_cands"] for r in e8_s], dtype=np.float64)
    ey = np.array([r["recall_at_8"] for r in e8_s], dtype=np.float64)
    zx = np.array([r["avg_cands"] for r in z8_s], dtype=np.float64)
    zy = np.array([r["recall_at_8"] for r in z8_s], dtype=np.float64)
    out = {}
    for tc in target_cands:
        if ex.min() <= tc <= ex.max() and zx.min() <= tc <= zx.max():
            re = float(np.interp(tc, ex, ey))
            rz = float(np.interp(tc, zx, zy))
            out[f"cands_{int(tc)}"] = {
                "e8_r8": round(re, 2),
                "z8_r8": round(rz, 2),
                "delta_e8_minus_z8": round(re - rz, 2),
            }
    return out


def run_exp3_probes_and_pareto(rng: np.random.Generator, M_single, M_double, perm) -> Dict:
    N, Q = 25_000, 400
    probe_rows = []
    for reg, mode, noise in [
        ("Isotropic (a=0.0)", "Double-SRHT", 0.35),
        ("LLM-Cone (cos~0.75 + 15x sink)", "SoftWhiten512+Double-SRHT", 0.35),
    ]:
        H, Qv, qt = generate_corpus(rng, N, Q, reg, query_noise_std=noise)
        ub_h, ub_q = preprocess_and_project(H, Qv, M_single, M_double, perm, mode)
        for alpha in (2.0, 2.45):
            idx_e8 = FastCSRIndex(ub_h, alpha=alpha, lattice="E8")
            idx_z8 = FastCSRIndex(ub_h, alpha=alpha, lattice="Z8")
            rh = idx_e8.query(ub_q, qt, P=3, heuristic=True)
            probe_rows.append(
                {
                    "regime": reg,
                    "preproc": mode,
                    "alpha": alpha,
                    "method": "E8-Heur-3P",
                    "P": 3,
                    **{k: v for k, v in rh.items() if k != "top1_ids"},
                }
            )
            for P in (1, 2, 3, 4, 6):
                re = idx_e8.query(ub_q, qt, P=P, heuristic=False)
                rz = idx_z8.query(ub_q, qt, P=P, heuristic=False)
                probe_rows.append(
                    {
                        "regime": reg,
                        "preproc": mode,
                        "alpha": alpha,
                        "method": "E8-Exact",
                        "P": P,
                        **{k: v for k, v in re.items() if k != "top1_ids"},
                    }
                )
                probe_rows.append(
                    {
                        "regime": reg,
                        "preproc": mode,
                        "alpha": alpha,
                        "method": "Z8-Exact",
                        "P": P,
                        **{k: v for k, v in rz.items() if k != "top1_ids"},
                    }
                )

    pareto_alphas = [1.414, 1.732, 2.0, 2.25, 2.45, 2.65, 2.83, 3.16, 3.46]
    pareto_settings = [
        ("Isotropic (noise=0.35)", "Isotropic (a=0.0)", "Double-SRHT", 0.35),
        ("Moderate (Double-SRHT)", "Moderate Anisotropy (a=0.7, 10x)", "Double-SRHT", 0.35),
        ("Moderate (SoftWhiten+2SRHT)", "Moderate Anisotropy (a=0.7, 10x)", "SoftWhiten512+Double-SRHT", 0.35),
        ("Severe (Double-SRHT)", "Severe Anisotropy (a=1.2, 20x)", "Double-SRHT", 0.28),
        ("Severe (SoftWhiten+2SRHT)", "Severe Anisotropy (a=1.2, 20x)", "SoftWhiten512+Double-SRHT", 0.28),
        ("LLM-Cone (SoftWhiten+2SRHT)", "LLM-Cone (cos~0.75 + 15x sink)", "SoftWhiten512+Double-SRHT", 0.35),
    ]
    pareto_rows = []
    corpus_cache = {}
    matched_deltas = {}
    for label, reg, mode, noise_std in pareto_settings:
        key = (reg, noise_std)
        if key not in corpus_cache:
            corpus_cache[key] = generate_corpus(rng, N, Q, reg, query_noise_std=noise_std)
        H, Qv, qt = corpus_cache[key]
        ub_h, ub_q = preprocess_and_project(H, Qv, M_single, M_double, perm, mode)
        s_rows = []
        for a in pareto_alphas:
            idx_e8 = FastCSRIndex(ub_h, alpha=a, lattice="E8")
            idx_z8 = FastCSRIndex(ub_h, alpha=a, lattice="Z8")
            for qname, idx, heur in [
                ("E8-Exact-3P", idx_e8, False),
                ("E8-Heur-3P", idx_e8, True),
                ("Z8-Exact-3P", idx_z8, False),
            ]:
                r = idx.query(ub_q, qt, P=3, heuristic=heur)
                row = {
                    "setting": label,
                    "regime": reg,
                    "preproc": mode,
                    "noise_std": noise_std,
                    "alpha": a,
                    "quantizer": qname,
                    **{k: v for k, v in r.items() if k != "top1_ids"},
                }
                pareto_rows.append(row)
                s_rows.append(row)
        e8_pts = [r for r in s_rows if r["quantizer"] == "E8-Exact-3P"]
        z8_pts = [r for r in s_rows if r["quantizer"] == "Z8-Exact-3P"]
        matched_deltas[label] = _interp_pareto_delta(e8_pts, z8_pts, [20, 40, 80, 150, 300])

    return {
        "probe_ablation": probe_rows,
        "pareto_sweep": pareto_rows,
        "matched_candidate_deltas": matched_deltas,
    }


# ---------------------------------------------------------------------------
# Exp 4: N=50,000 Hard Near-Collision (cos 0.90-0.96) + 5x Sequential Overwrites
# ---------------------------------------------------------------------------
def run_exp4_stress_test(rng: np.random.Generator, M_single, M_double, perm) -> Dict:
    N_BASE = 50_000
    Q = 400
    N_DIST = 10   # 10 hard distractors/target at cos in [0.90, 0.96]
    N_OVER = 5    # 5 sequential versions (v1..v5), v1..v4 superseded, v5 alive

    def to_unit_l2(X: np.ndarray) -> np.ndarray:
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)

    stress_results = []
    for reg in ("Moderate Anisotropy (a=0.7, 10x)", "LLM-Cone (cos~0.75 + 15x sink)"):
        # Build base semantic states first so cos in [0.90, 0.96] is exact in semantic space,
        # then apply the layer's shared cone+sink bias (for LLM-Cone) to all episodes & queries uniformly.
        is_cone = reg.startswith("LLM-Cone")
        spec = (np.arange(1, D_MODEL + 1, dtype=np.float32) ** (-0.7))
        spec /= np.sqrt(np.mean(spec ** 2))
        sem_base = rng.standard_normal((N_BASE, D_MODEL), dtype=np.float32) * spec[None, :]
        if not is_cone:
            sem_base[:, OUTLIER_COLS_5PCT] *= np.float32(10.0)
        H_u = to_unit_l2(sem_base)
        q_base_idx = rng.choice(N_BASE, size=Q, replace=False)
        targets_u = H_u[q_base_idx]

        # Build 10 hard distractors/target with EXACT cosine in [0.90, 0.96]
        dist_vecs = np.empty((Q * N_DIST, D_MODEL), dtype=np.float32)
        dist_cos_actual = []
        rand_pool = H_u[rng.choice(N_BASE, size=Q * N_DIST, replace=False)]
        for qi in range(Q):
            t_vec = targets_u[qi]
            w = rand_pool[qi * N_DIST : (qi + 1) * N_DIST].copy()
            w -= (w @ t_vec)[:, None] * t_vec[None, :]
            w /= np.linalg.norm(w, axis=1, keepdims=True) + 1e-8
            c = rng.uniform(0.90, 0.96, size=(N_DIST, 1)).astype(np.float32)
            d = c * t_vec[None, :] + np.sqrt(1.0 - c ** 2) * w
            d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-8
            dist_vecs[qi * N_DIST : (qi + 1) * N_DIST] = d
            dist_cos_actual.append(d @ t_vec)
        dist_cos_arr = np.concatenate(dist_cos_actual)

        # Build 5 sequential overwrites (v1 at q_base_idx, v2..v5 appended with cos=0.992/step drift)
        over_vecs = np.empty((Q * (N_OVER - 1), D_MODEL), dtype=np.float32)
        v5_indices = np.empty(Q, dtype=np.int32)
        stale_sets = [set() for _ in range(Q)]
        dist_sets = [set(range(N_BASE + qi * N_DIST, N_BASE + (qi + 1) * N_DIST)) for qi in range(Q)]

        N_AFTER_DIST = N_BASE + Q * N_DIST
        N_TOTAL = N_AFTER_DIST + Q * (N_OVER - 1)
        version_superseded = np.full(N_TOTAL, 0x7FFFFFFF, dtype=np.int32)
        over_pool = H_u[rng.choice(N_BASE, size=Q * (N_OVER - 1), replace=False)]

        for qi in range(Q):
            stale_sets[qi].add(int(q_base_idx[qi]))
            version_superseded[q_base_idx[qi]] = 2
            cur = targets_u[qi].copy()
            for step_k in range(2, N_OVER + 1):
                w = over_pool[qi * (N_OVER - 1) + (step_k - 2)].copy()
                w -= float(np.dot(w, cur)) * cur
                w /= float(np.linalg.norm(w)) + 1e-8
                c_step = np.float32(0.992)
                cur = c_step * cur + np.sqrt(np.float32(1.0) - c_step ** 2) * w
                cur /= float(np.linalg.norm(cur)) + 1e-8
                slot = N_AFTER_DIST + qi * (N_OVER - 1) + (step_k - 2)
                over_vecs[qi * (N_OVER - 1) + (step_k - 2)] = cur
                if step_k < N_OVER:
                    version_superseded[slot] = step_k + 1
                    stale_sets[qi].add(slot)
                else:
                    v5_indices[qi] = slot

        sem_all = np.vstack([H_u, dist_vecs, over_vecs]) * math.sqrt(D_MODEL)
        v5_u = sem_all[v5_indices] / math.sqrt(D_MODEL)
        q_w = H_u[rng.choice(N_BASE, size=Q, replace=False)].copy()
        q_w -= np.sum(q_w * v5_u, axis=1, keepdims=True) * v5_u
        q_w /= np.linalg.norm(q_w, axis=1, keepdims=True) + 1e-8
        c_q = np.float32(0.968)
        sem_q = (c_q * v5_u + np.sqrt(np.float32(1.0) - c_q ** 2) * q_w) * math.sqrt(D_MODEL)

        if is_cone:
            mean_dir = rng.standard_normal((1, D_MODEL), dtype=np.float32)
            mean_dir /= np.sqrt(np.mean(mean_dir ** 2))
            sink_bias = rng.choice([-1.0, 1.0], size=(1, len(SINK_COLS_6))).astype(np.float32) * np.float32(15.0)
            H_all = apply_llm_cone(sem_all, mean_dir, sink_bias, 15.0 * 0.15, rng)
            Q_all = apply_llm_cone(sem_q, mean_dir, sink_bias, 15.0 * 0.15, rng)
        else:
            H_all, Q_all = sem_all, sem_q

        configs = [
            ("v0.2: Single-SRHT + Heur-3P-E8 (a=2.0)", "Single-SRHT", "E8", 2.0, True),
            ("v0.2: Single-SRHT + Ex-3P-Z8 (a=2.0)", "Single-SRHT", "Z8", 2.0, False),
            ("Up-A: Double-SRHT + Ex-3P-E8 (a=2.45)", "Double-SRHT", "E8", 2.45, False),
            ("Up-A: Double-SRHT + Ex-3P-Z8 (a=2.45)", "Double-SRHT", "Z8", 2.45, False),
            ("Up-B: SoftWhiten+2SRHT + Ex-3P-E8 (a=2.0)", "SoftWhiten512+Double-SRHT", "E8", 2.0, False),
            ("Up-B: SoftWhiten+2SRHT + Ex-3P-E8 (a=2.45)", "SoftWhiten512+Double-SRHT", "E8", 2.45, False),
            ("Up-B: SoftWhiten+2SRHT + Ex-3P-Z8 (a=2.45)", "SoftWhiten512+Double-SRHT", "Z8", 2.45, False),
            ("Up-C: HardWhiten+2SRHT + Ex-3P-E8 (a=2.45)", "HardWhiten512+Double-SRHT", "E8", 2.45, False),
        ]

        proj_cache = {}
        for cfg_name, mode, lat, alpha, heur in configs:
            if mode not in proj_cache:
                proj_cache[mode] = preprocess_and_project(H_all, Q_all, M_single, M_double, perm, mode)
            ub_h, ub_q = proj_cache[mode]
            idx = FastCSRIndex(ub_h, alpha=alpha, lattice=lat)

            res_ver = idx.query(
                ub_q, v5_indices, P=3, heuristic=heur, version_superseded=version_superseded, current_version=5
            )
            res_nover = idx.query(ub_q, v5_indices, P=3, heuristic=heur, version_superseded=None)

            top1_ver = res_ver["top1_ids"]
            top1_nover = res_nover["top1_ids"]
            dist_intrusion = sum(1 for qi in range(Q) if int(top1_ver[qi]) in dist_sets[qi])
            stale_leak_ver = sum(1 for qi in range(Q) if int(top1_ver[qi]) in stale_sets[qi])
            stale_leak_nover = sum(1 for qi in range(Q) if int(top1_nover[qi]) in stale_sets[qi])

            stress_results.append(
                {
                    "regime": reg,
                    "config": cfg_name,
                    "n_total_indexed": int(N_TOTAL),
                    "latest_v5_r1": res_ver["recall_at_1"],
                    "latest_v5_r8": res_ver["recall_at_8"],
                    "distractor_top1_pct": round(100.0 * dist_intrusion / Q, 2),
                    "stale_leak_with_versioning_pct": round(100.0 * stale_leak_ver / Q, 2),
                    "stale_leak_without_versioning_pct": round(100.0 * stale_leak_nover / Q, 2),
                    "avg_cands": res_ver["avg_cands"],
                    "max_bucket_load": res_ver["max_bucket_load"],
                    "probe_clip_pct": res_ver["probe_clip_pct"],
                    "distractor_cos_min": round(float(dist_cos_arr.min()), 4),
                    "distractor_cos_max": round(float(dist_cos_arr.max()), 4),
                }
            )
    return {"stress_results": stress_results}


# ---------------------------------------------------------------------------
# Publication-Grade 300-DPI 2x2 Figure
# ---------------------------------------------------------------------------
def make_pareto_figure(exp1: List[Dict], exp2: List[Dict], exp3: Dict, exp4: Dict, out_png: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 8.8,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": True,
            "legend.framealpha": 0.93,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.6), dpi=300)
    axA, axB = axes[0]
    axC, axD = axes[1]

    # --- Panel A: Sphere-Shell MSE & Entropy on S^7 ---
    alphas = [r["alpha"] for r in exp1]
    e8_mse = [r["e8_mse"] for r in exp1]
    z8_mse = [r["z8_mse"] for r in exp1]
    e8_h = [r["e8_entropy_bits"] for r in exp1]
    z8_h = [r["z8_entropy_bits"] for r in exp1]

    axA.plot(alphas, e8_mse, "o-", color="#0072B2", lw=2.2, ms=5.5, label=r"$E_8$ MSE (14% lower)")
    axA.plot(alphas, z8_mse, "s--", color="#D55E00", lw=2.0, ms=5.0, label=r"$\mathbb{Z}^8$ MSE")
    axA.axhline(8 * 929 / 12960, color="#0072B2", ls=":", lw=1.0, alpha=0.6)
    axA.axhline(8 / 12.0, color="#D55E00", ls=":", lw=1.0, alpha=0.6)
    axA.axvline(3.0 / math.sqrt(2.0), color="#475569", ls="-.", lw=1.3, alpha=0.85)
    axA.text(2.16, 0.628, r"Root cutoff $\alpha^*=3/\sqrt{2}\approx 2.12$", fontsize=7.8, color="#334155")
    axA.set_xlabel(r"Shell Radius $\alpha$ on $\alpha S^7$")
    axA.set_ylabel(r"Quantization MSE $\mathbb{E}[\|v - Q(v)\|^2]$")
    axA.set_ylim(0.52, 0.72)
    axA.grid(True, alpha=0.22)

    axA2 = axA.twinx()
    axA2.spines["top"].set_visible(False)
    axA2.plot(alphas, e8_h, "^-", color="#009E73", lw=1.7, ms=4.5, alpha=0.9, label=r"$E_8$ Entropy $H$ (bits)")
    axA2.plot(alphas, z8_h, "v:", color="#CC79A7", lw=1.7, ms=4.5, alpha=0.9, label=r"$\mathbb{Z}^8$ Entropy $H$ (bits)")
    axA2.set_ylabel("Occupied Cell Entropy $H$ (bits)", color="#007A59")
    axA2.tick_params(axis="y", colors="#007A59")
    axA2.set_ylim(5.5, 17.5)
    h1, l1 = axA.get_legend_handles_labels()
    h2, l2 = axA2.get_legend_handles_labels()
    axA.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.5)
    axA.set_title("A. Uniform $S^7$ Geometry: MSE vs. Cell Entropy")

    # --- Panel B: Preprocessing Ablation on Max Bucket Load (Severe + LLM-Cone) ---
    preprocs = [
        "No-SRHT",
        "Single-SRHT",
        "Double-SRHT",
        "MeanCenter512+Double-SRHT",
        "SoftWhiten512+Double-SRHT",
        "HardWhiten512+Double-SRHT",
    ]
    short_p = ["No\nSRHT", "Single\nSRHT", "Double\nSRHT", "MeanCtr\n+2SRHT", "SoftWh\n+2SRHT", "HardWh\n+2SRHT"]
    x = np.arange(len(preprocs))
    w = 0.20

    def get_loads(reg, q):
        return [
            next(r["max_bucket_load"] for r in exp2 if r["regime"] == reg and r["preproc"] == p and r["quantizer"] == q)
            for p in preprocs
        ]

    e8_sev = get_loads("Severe Anisotropy (a=1.2, 20x)", "E8-Exact-3P")
    z8_sev = get_loads("Severe Anisotropy (a=1.2, 20x)", "Z8-Exact-3P")
    e8_cone = get_loads("LLM-Cone (cos~0.75 + 15x sink)", "E8-Exact-3P")
    z8_cone = get_loads("LLM-Cone (cos~0.75 + 15x sink)", "Z8-Exact-3P")

    axB.bar(x - 1.5 * w, e8_sev, w, color="#0072B2", edgecolor="#0F172A", lw=0.6, label=r"$E_8$ Severe (a=1.2, 20x)")
    axB.bar(x - 0.5 * w, z8_sev, w, color="#56B4E9", edgecolor="#0F172A", lw=0.6, label=r"$\mathbb{Z}^8$ Severe (a=1.2, 20x)")
    axB.bar(x + 0.5 * w, e8_cone, w, color="#D55E00", edgecolor="#0F172A", lw=0.6, label=r"$E_8$ LLM-Cone (15x sink)")
    axB.bar(x + 1.5 * w, z8_cone, w, color="#E69F00", edgecolor="#0F172A", lw=0.6, label=r"$\mathbb{Z}^8$ LLM-Cone (15x sink)")
    axB.set_yscale("log")
    axB.axhline(48, color="#DC2626", ls="--", lw=1.2, label="probe_cap = 48")
    axB.set_xticks(x)
    axB.set_xticklabels(short_p, fontsize=8.0)
    axB.set_ylabel("Max Bucket Load (log scale, N=25,000, $\\alpha$=2.0)")
    axB.set_title("B. Eliminating Hadamard-Root Resonance & Sink Hot-Spotting")
    axB.grid(True, axis="y", alpha=0.25)
    axB.legend(loc="upper right", fontsize=7.2, ncol=2)

    # --- Panel C: Fair Recall@8 vs Avg Candidates Pareto Frontier ---
    pareto = exp3["pareto_sweep"]
    plot_specs = [
        ("Isotropic (noise=0.35)", "E8-Exact-3P", "#0072B2", "o-", 2.2, r"$E_8$ Ex-3P (Iso, $\sigma$=0.35)"),
        ("Isotropic (noise=0.35)", "Z8-Exact-3P", "#D55E00", "s--", 2.0, r"$\mathbb{Z}^8$ Ex-3P (Iso, $\sigma$=0.35)"),
        ("LLM-Cone (SoftWhiten+2SRHT)", "E8-Exact-3P", "#009E73", "D-", 2.1, r"$E_8$ Ex-3P (LLM-Cone+SoftWh)"),
        ("LLM-Cone (SoftWhiten+2SRHT)", "Z8-Exact-3P", "#CC79A7", "v--", 1.9, r"$\mathbb{Z}^8$ Ex-3P (LLM-Cone+SoftWh)"),
        ("Severe (SoftWhiten+2SRHT)", "E8-Exact-3P", "#0F172A", "P-", 1.8, r"$E_8$ Ex-3P (Severe+SoftWh)"),
        ("Severe (SoftWhiten+2SRHT)", "Z8-Exact-3P", "#64748B", "X--", 1.7, r"$\mathbb{Z}^8$ Ex-3P (Severe+SoftWh)"),
    ]
    for setting, qname, col, fmt, lw, lbl in plot_specs:
        pts = [r for r in pareto if r["setting"] == setting and r["quantizer"] == qname]
        pts.sort(key=lambda r: r["avg_cands"])
        xs = [r["avg_cands"] for r in pts]
        ys = [r["recall_at_8"] for r in pts]
        axC.plot(xs, ys, fmt, color=col, lw=lw, ms=4.8, label=lbl)
        if setting == "Isotropic (noise=0.35)" and qname == "E8-Exact-3P":
            for r in pts:
                if r["alpha"] == 2.83:
                    axC.annotate("a=2.83", (r["avg_cands"], r["recall_at_8"]), textcoords="offset points", xytext=(-32, 3), fontsize=7.3, color="#005587")
                elif r["alpha"] == 2.45:
                    axC.annotate("a=2.45", (r["avg_cands"], r["recall_at_8"]), textcoords="offset points", xytext=(-4, 6), fontsize=7.3, color="#005587")
                elif r["alpha"] == 2.0:
                    axC.annotate("a=2.0", (r["avg_cands"], r["recall_at_8"]), textcoords="offset points", xytext=(-6, 6), fontsize=7.3, color="#005587")
                elif r["alpha"] == 1.414:
                    axC.annotate("a=1.41\n(root clip)", (r["avg_cands"], r["recall_at_8"]), textcoords="offset points", xytext=(-36, -24), fontsize=7.0, color="#005587")

    axC.set_xscale("log")
    axC.set_xlabel("Average Candidates Evaluated per Query (log scale, lower = faster)")
    axC.set_ylabel("Recall@8 (%)")
    axC.set_ylim(58, 103.5)
    axC.grid(True, which="both", alpha=0.22)
    axC.legend(loc="lower right", fontsize=7.3)
    axC.set_title("C. Fair Recall@8 vs. Candidates Pareto Frontier (Sweeping $\\alpha$)")

    # --- Panel D: N=50,000 Hard Near-Collision + 5x Overwrite Stress Test ---
    sr_mod = [r for r in exp4["stress_results"] if r["regime"] == "Moderate Anisotropy (a=0.7, 10x)"]
    sr_cone = [r for r in exp4["stress_results"] if r["regime"] == "LLM-Cone (cos~0.75 + 15x sink)"]
    keep_idx = [0, 1, 2, 3, 5, 6, 7]
    labels_d = [
        "v0.2 E8\n1-SRHT\na=2.0",
        "v0.2 Z8\n1-SRHT\na=2.0",
        "Ex-E8\n2-SRHT\na=2.45",
        "Ex-Z8\n2-SRHT\na=2.45",
        "SoftWh\nEx-E8\na=2.45",
        "SoftWh\nEx-Z8\na=2.45",
        "HardWh\nEx-E8\na=2.45",
    ]
    xd = np.arange(len(keep_idx))
    wd = 0.21
    r8_mod = [sr_mod[i]["latest_v5_r8"] for i in keep_idx]
    r1_mod = [sr_mod[i]["latest_v5_r1"] for i in keep_idx]
    r8_cone = [sr_cone[i]["latest_v5_r8"] for i in keep_idx]
    r1_cone = [sr_cone[i]["latest_v5_r1"] for i in keep_idx]

    axD.bar(xd - 1.5 * wd, r8_mod, wd, color="#0072B2", edgecolor="#0F172A", lw=0.6, label="Mod Aniso: v5 R@8")
    axD.bar(xd - 0.5 * wd, r1_mod, wd, color="#56B4E9", edgecolor="#0F172A", lw=0.6, label="Mod Aniso: v5 R@1")
    axD.bar(xd + 0.5 * wd, r8_cone, wd, color="#D55E00", edgecolor="#0F172A", lw=0.6, label="LLM-Cone: v5 R@8")
    axD.bar(xd + 1.5 * wd, r1_cone, wd, color="#E69F00", edgecolor="#0F172A", lw=0.6, label="LLM-Cone: v5 R@1")
    for idx_pos, i in enumerate(keep_idx):
        ml_c = sr_cone[i]["max_bucket_load"]
        axD.text(
            idx_pos,
            max(r8_mod[idx_pos], r8_cone[idx_pos]) + 1.8,
            f"coneL\n{ml_c}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#334155",
        )
    axD.set_xticks(xd)
    axD.set_xticklabels(labels_d, fontsize=7.5)
    axD.set_ylabel("Latest-v5 Retrieval Accuracy (%)")
    axD.set_ylim(0, 118)
    axD.grid(True, axis="y", alpha=0.25)
    axD.legend(loc="lower right", fontsize=7.2, ncol=2)
    axD.set_title("D. N=50K Stress Test (10 Distractors cos 0.90–0.96 + 5x Overwrites)")

    fig.suptitle(
        "CRLEM-v2 Target A Geometry Audit: E8 vs. Z^8 Pareto Frontier, Hadamard-Root Resonance & Soft-Whitening",
        fontsize=11.3,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_png, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def main():
    t_start = time.perf_counter()
    rng = np.random.default_rng(SEED)
    signs1 = rng.choice([-1.0, 1.0], size=(D_PAD,)).astype(np.float32)
    signs2 = rng.choice([-1.0, 1.0], size=(D_PAD,)).astype(np.float32)
    perm = rng.permutation(D_PAD)[:KEY_DIM]
    M_single, M_double = build_fused_srht_matrices(signs1, signs2, perm)

    print("[Exp 0] Verifying exact top-6 E8/Z8 decoders, fused SRHT, & Hadamard-Root threshold...")
    t0 = time.perf_counter()
    exp0 = verify_math_invariants(rng, signs1, signs2, perm, M_single, M_double)
    print(f"  PASS in {time.perf_counter()-t0:.2f}s | E8 err={exp0['exact_e8_top6_max_d2_err']:.1e}, "
          f"SRHT2 err={exp0['fused_double_srht_max_err']:.1e}, "
          f"Heur3 miss @ a=2.0: {exp0['heuristic_3probe_audit']['alpha_2.0']['heuristic_miss_global_top3_pct']}%")

    print("[Exp 1] Uniform S^7 Sphere-Shell Geometry Diagnostics (N=100,000)...")
    t0 = time.perf_counter()
    exp1 = run_exp1_sphere_geometry(rng)
    print(f"  Done in {time.perf_counter()-t0:.2f}s")
    for r in exp1:
        print(f"  a={r['alpha']:5.3f} | uniq E8={r['e8_unique_cells']:5d} Z8={r['z8_unique_cells']:5d} | "
              f"H E8={r['e8_entropy_bits']:5.2f} Z8={r['z8_entropy_bits']:5.2f} | "
              f"MSE E8={r['e8_mse']:.4f} Z8={r['z8_mse']:.4f} (-{r['mse_reduction_pct']:.1f}%) | "
              f"root_n2=2: {r['e8_root_shell_n2_eq_2_pct']:.2f}%")

    print("\n[Exp 2] Single-SRHT vs Double-SRHT vs MeanCenter/SoftWhiten/HardWhiten (N=25,000)...")
    t0 = time.perf_counter()
    exp2 = run_exp2_preprocessing(rng, M_single, M_double, perm)
    print(f"  Done in {time.perf_counter()-t0:.2f}s")
    for reg in ("Moderate Anisotropy (a=0.7, 10x)", "Severe Anisotropy (a=1.2, 20x)", "LLM-Cone (cos~0.75 + 15x sink)"):
        print(f"  --- {reg} ---")
        for mode in (
            "No-SRHT",
            "Single-SRHT",
            "Double-SRHT",
            "MeanCenter512+Double-SRHT",
            "SoftWhiten512+Double-SRHT",
            "HardWhiten512+Double-SRHT",
        ):
            re = next(r for r in exp2 if r["regime"] == reg and r["preproc"] == mode and r["quantizer"] == "E8-Exact-3P")
            rz = next(r for r in exp2 if r["regime"] == reg and r["preproc"] == mode and r["quantizer"] == "Z8-Exact-3P")
            print(f"    {mode:26s} | E8 R@8={re['recall_at_8']:5.2f}% c={re['avg_cands']:5.1f} maxL={re['max_bucket_load']:5d} (n2={re['hot_cell_norm2']:2d}) | "
                  f"Z8 R@8={rz['recall_at_8']:5.2f}% c={rz['avg_cands']:5.1f} maxL={rz['max_bucket_load']:5d}")

    print("\n[Exp 3] Exact Top-P Probes (P=1,2,3,4,6) & Fair Pareto Sweep...")
    t0 = time.perf_counter()
    exp3 = run_exp3_probes_and_pareto(rng, M_single, M_double, perm)
    print(f"  Done in {time.perf_counter()-t0:.2f}s")
    print("  --- Probe Budget Ablation (Isotropic, noise=0.35, alpha=2.45) ---")
    for r in exp3["probe_ablation"]:
        if r["regime"] == "Isotropic (a=0.0)" and r["alpha"] == 2.45:
            print(f"    {r['method']:11s} P={r['P']} | R@1={r['recall_at_1']:5.2f}% R@8={r['recall_at_8']:5.2f}% cands={r['avg_cands']:5.1f}")
    print("  --- Matched-Candidate Pareto Deltas (E8-Exact-3P minus Z8-Exact-3P, R@8 pct pts) ---")
    for setting, dmap in exp3["matched_candidate_deltas"].items():
        parts = [f"{k}: E8={v['e8_r8']:.1f}% vs Z8={v['z8_r8']:.1f}% ({v['delta_e8_minus_z8']:+.2f})" for k, v in dmap.items()]
        print(f"    {setting:30s} | " + " | ".join(parts))

    print("\n[Exp 4] N=50,000 Hard Near-Collision (cos 0.90-0.96) + 5x Overwrite Stress Test...")
    t0 = time.perf_counter()
    exp4 = run_exp4_stress_test(rng, M_single, M_double, perm)
    print(f"  Done in {time.perf_counter()-t0:.2f}s")
    for r in exp4["stress_results"]:
        print(f"  [{r['regime'][:8]}] {r['config']:43s} | v5 R@1={r['latest_v5_r1']:5.2f}% R@8={r['latest_v5_r8']:5.2f}% | "
              f"distT1={r['distractor_top1_pct']:5.2f}% stale(ver/no)={r['stale_leak_with_versioning_pct']:.1f}/{r['stale_leak_without_versioning_pct']:.1f}% | "
              f"cands={r['avg_cands']:5.1f} maxL={r['max_bucket_load']:5d}")

    total_sec = round(time.perf_counter() - t_start, 2)
    receipt = {
        "disclaimer": "Pure-CPU Geometric & Anisotropy Investigation (NumPy/SciPy, synthetic power-law + LLM-cone vectors; NOT LLM end-to-end).",
        "total_runtime_sec": total_sec,
        "seed": SEED,
        "arch_config": {
            "d_model": D_MODEL,
            "d_pad": D_PAD,
            "b_bands": B_BANDS,
            "key_dim": KEY_DIM,
            "num_buckets": NUM_BUCKETS,
            "probe_cap": PROBE_CAP,
        },
        "exp0_math_verification": exp0,
        "exp1_sphere_geometry": exp1,
        "exp2_preprocessing_ablation": exp2,
        "exp3_probes_and_pareto": exp3,
        "exp4_stress_test_50k": exp4,
    }

    json_path = OUT_DIR / "e8_vs_z8_pareto_receipt.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)

    png_path = OUT_DIR / "e8_vs_z8_pareto.png"
    make_pareto_figure(exp1, exp2, exp3, exp4, png_path)
    print(f"\n[OK] Total runtime: {total_sec:.2f}s | Saved {json_path.name} and {png_path.name}")


if __name__ == "__main__":
    main()
