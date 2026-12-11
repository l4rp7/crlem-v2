#!/usr/bin/env python3
"""
CRLEM-v2 Deep CPU Anisotropic Geometric Ablation Suite (Pure NumPy/SciPy)
=========================================================================
Explicitly labeled: CPU Geometric/Algorithmic Ablation (NOT LLM end-to-end).
Tests how SRHT FWHT + 3-Probe E8 performs vs. No-SRHT, 1-Probe E8, 3-Probe Z^8,
and SimHash under realistic transformer hidden-state anisotropy (power-law
spectra + outlier channels) at N=25,000 episodes (d=896 -> 1024, B=8, K=64).
"""

import json
import time
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from test_e8_math import closed_form_e8_3probe


SEED = 20261210
N_EPISODES = 25_000
N_QUERIES = 400
D_MODEL = 896
D_PAD = 1024
B_BANDS = 8
KEY_DIM = 64
NUM_BUCKETS = 1 << 16  # 65,536 buckets/band
BUCKET_MASK = NUM_BUCKETS - 1
SHELL_ALPHA = 2.0
PROBE_CAP = 48
QUERY_NOISE_STD = 0.30


def fwht_f32_chunked(x: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
    """L3-cache-friendly float32 Sylvester FWHT along last dim."""
    N, D = x.shape
    out = np.empty_like(x, dtype=np.float32)
    scale = np.float32(D ** -0.5)
    for s in range(0, N, chunk_size):
        h = x[s : s + chunk_size].astype(np.float32, copy=True)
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


def hash_points_u64(q: np.ndarray) -> np.ndarray:
    q2 = np.clip(np.rint(q * 2.0).astype(np.int64), -63, 63) + 64
    shifts = np.arange(0, 64, 8, dtype=np.uint64)
    packed = np.sum(q2.astype(np.uint64) << shifts, axis=-1)
    h = packed
    h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    h = h ^ (h >> np.uint64(31))
    return (h & np.uint64(BUCKET_MASK)).astype(np.int32)


def encode_z8_3probe(v: np.ndarray) -> np.ndarray:
    z = np.rint(v)
    delta = v - z
    step = np.where(delta >= 0.0, 1.0, -1.0)
    order = np.argsort(-np.abs(delta), axis=-1)
    i0, i1 = order[..., 0], order[..., 1]
    p1, p2 = z.copy(), z.copy()
    rows = np.arange(v.shape[0])
    p1[rows, i0] += step[rows, i0]
    p2[rows, i1] += step[rows, i1]
    return np.stack([z, p1, p2], axis=1)


def encode_simhash_3probe(u: np.ndarray) -> np.ndarray:
    s = np.where(u >= 0.0, 1.0, -1.0)
    order = np.argsort(np.abs(u), axis=-1)
    i0, i1 = order[..., 0], order[..., 1]
    p1, p2 = s.copy(), s.copy()
    rows = np.arange(u.shape[0])
    p1[rows, i0] *= -1.0
    p2[rows, i1] *= -1.0
    return np.stack([s, p1, p2], axis=1)


def generate_anisotropic_corpus(rng: np.random.Generator, alpha_spec: float, outlier_mult: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    spec = (np.arange(1, D_MODEL + 1, dtype=np.float32) ** (-alpha_spec))
    spec /= np.sqrt(np.mean(spec ** 2))
    raw = rng.standard_normal((N_EPISODES, D_MODEL), dtype=np.float32) * spec[None, :]
    if outlier_mult > 1.0:
        n_out = max(1, int(0.05 * D_MODEL))
        out_cols = rng.choice(D_MODEL, size=n_out, replace=False)
        raw[:, out_cols] *= outlier_mult
    rms = np.sqrt(np.mean(raw ** 2, axis=1, keepdims=True) + 1e-6)
    H = raw / rms

    q_targets = rng.choice(N_EPISODES, size=N_QUERIES, replace=False)
    noise = rng.standard_normal((N_QUERIES, D_MODEL), dtype=np.float32) * spec[None, :]
    noise /= np.sqrt(np.mean(noise ** 2, axis=1, keepdims=True) + 1e-6)
    Q = H[q_targets] + QUERY_NOISE_STD * noise
    Q /= np.sqrt(np.mean(Q ** 2, axis=1, keepdims=True) + 1e-6)
    return H, Q, q_targets


def project_bands(X: np.ndarray, signs: np.ndarray, perm: np.ndarray, use_srht: bool) -> np.ndarray:
    padded = np.pad(X, ((0, 0), (0, D_PAD - D_MODEL)))
    y = fwht_f32_chunked(padded * signs[None, :]) if use_srht else padded
    u = y[:, perm].reshape(-1, B_BANDS, 8)
    norms = np.linalg.norm(u, axis=-1, keepdims=True) + 1e-6
    return u / norms


def quantize_bands(unit_bands: np.ndarray, method: str) -> np.ndarray:
    N, B, _ = unit_bands.shape
    flat_u = unit_bands.reshape(N * B, 8).astype(np.float64)
    v = flat_u * SHELL_ALPHA
    if method == "e8_3probe":
        pts = closed_form_e8_3probe(v)
    elif method == "e8_1probe":
        pts = closed_form_e8_3probe(v)[:, :1, :]
    elif method == "z8_3probe":
        pts = encode_z8_3probe(v)
    elif method == "simhash":
        pts = encode_simhash_3probe(flat_u)
    else:
        raise ValueError(method)
    return hash_points_u64(pts).reshape(N, B, -1)


def evaluate_preprojected(
    ub_h: np.ndarray,
    ub_q: np.ndarray,
    q_targets: np.ndarray,
    method: str,
) -> Dict:
    t0 = time.perf_counter()
    buckets_h = quantize_bands(ub_h, method)[:, :, 0]
    buckets_q = quantize_bands(ub_q, method)

    offsets = np.zeros((B_BANDS, NUM_BUCKETS + 1), dtype=np.int32)
    postings = np.empty((B_BANDS, N_EPISODES), dtype=np.int32)
    max_loads = []
    for b in range(B_BANDS):
        order = np.argsort(buckets_h[:, b], kind="mergesort")
        postings[b] = order.astype(np.int32)
        counts = np.bincount(buckets_h[:, b], minlength=NUM_BUCKETS).astype(np.int32)
        offsets[b, 1:] = np.cumsum(counts)
        max_loads.append(int(counts.max()))

    rerank_h = np.clip(np.rint(ub_h.reshape(N_EPISODES, KEY_DIM) * 127.0), -127, 127).astype(np.int8)
    rerank_q = np.clip(np.rint(ub_q.reshape(N_QUERIES, KEY_DIM) * 127.0), -127, 127).astype(np.int8)

    hits1, hits8 = 0, 0
    cand_counts = []
    for qi in range(N_QUERIES):
        cands_list = []
        for b in range(B_BANDS):
            for p_idx in range(buckets_q.shape[2]):
                bid = int(buckets_q[qi, b, p_idx])
                lo = int(offsets[b, bid])
                hi = min(lo + PROBE_CAP, int(offsets[b, bid + 1]))
                if hi > lo:
                    cands_list.append(postings[b, lo:hi])
        if not cands_list:
            cand_counts.append(0)
            continue
        cands = np.unique(np.concatenate(cands_list))
        cand_counts.append(int(cands.size))
        scores = rerank_h[cands].astype(np.float32) @ rerank_q[qi].astype(np.float32)
        top_ids = cands[np.argsort(-scores)[:8]]
        target = int(q_targets[qi])
        if top_ids[0] == target:
            hits1 += 1
        if target in top_ids:
            hits8 += 1

    return {
        "recall_at_1": round(100.0 * hits1 / N_QUERIES, 2),
        "recall_at_8": round(100.0 * hits8 / N_QUERIES, 2),
        "avg_cands": round(float(np.mean(cand_counts)), 1),
        "max_bucket_load": int(max(max_loads)),
        "sec": round(time.perf_counter() - t0, 2),
    }


def main():
    rng = np.random.default_rng(SEED)
    signs = rng.choice([-1.0, 1.0], size=(D_PAD,)).astype(np.float32)
    perm = rng.permutation(D_PAD)[:KEY_DIM]

    regimes = [
        ("Isotropic (a=0.0)", 0.0, 1.0),
        ("Moderate Anisotropy (a=0.7, 10x outliers)", 0.7, 10.0),
        ("Severe Anisotropy (a=1.2, 20x outliers)", 1.2, 20.0),
    ]
    configs = [
        ("CRLEM-v2 (SRHT + 3P-E8)", "e8_3probe", True),
        ("No-SRHT + 3P-E8", "e8_3probe", False),
        ("SRHT + 1P-E8", "e8_1probe", True),
        ("SRHT + 3P-Z8", "z8_3probe", True),
        ("SRHT + 3P-SimHash", "simhash", True),
    ]

    receipt = {
        "disclaimer": "CPU Geometric/Algorithmic Ablation on synthetic power-law anisotropic vectors (NOT LLM end-to-end).",
        "config": {
            "n_episodes": N_EPISODES,
            "n_queries": N_QUERIES,
            "d_model": D_MODEL,
            "b_bands": B_BANDS,
            "key_dim": KEY_DIM,
            "num_buckets": NUM_BUCKETS,
            "probe_cap": PROBE_CAP,
            "query_noise_std": QUERY_NOISE_STD,
        },
        "results": [],
    }

    print(f"=== CRLEM-v2 CPU Anisotropic Ablation (N={N_EPISODES:,}, Q={N_QUERIES}, noise={QUERY_NOISE_STD}) ===")
    for reg_name, alpha_s, out_m in regimes:
        H, Q, q_targets = generate_anisotropic_corpus(rng, alpha_s, out_m)
        ub_cache = {
            True: (project_bands(H, signs, perm, True), project_bands(Q, signs, perm, True)),
            False: (project_bands(H, signs, perm, False), project_bands(Q, signs, perm, False)),
        }
        print(f"\n--- Regime: {reg_name} ---")
        for cfg_name, method, use_srht in configs:
            ub_h, ub_q = ub_cache[use_srht]
            res = evaluate_preprojected(ub_h, ub_q, q_targets, method)
            row = {"regime": reg_name, "method": cfg_name, **res}
            receipt["results"].append(row)
            print(
                f"  {cfg_name:24s} | R@1={res['recall_at_1']:5.1f}% | R@8={res['recall_at_8']:5.1f}% | "
                f"avg_cands={res['avg_cands']:6.1f} | max_load={res['max_bucket_load']:5d} | {res['sec']}s"
            )

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "cpu_geometric_ablation_receipt.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6), dpi=300)
    reg_labels = ["Isotropic\n(a=0.0)", "Moderate\n(a=0.7, 10x)", "Severe\n(a=1.2, 20x)"]
    x = np.arange(len(reg_labels))
    width = 0.15
    palette = ["#0072B2", "#D55E00", "#56B4E9", "#E69F00", "#64748B"]

    for i, (cfg_name, _, _) in enumerate(configs):
        r8_vals = [r["recall_at_8"] for r in receipt["results"] if r["method"] == cfg_name]
        load_vals = [r["max_bucket_load"] for r in receipt["results"] if r["method"] == cfg_name]
        ax1.bar(x + (i - 2) * width, r8_vals, width=width, label=cfg_name, color=palette[i], edgecolor="#0F172A", lw=0.6)
        ax2.bar(x + (i - 2) * width, load_vals, width=width, label=cfg_name, color=palette[i], edgecolor="#0F172A", lw=0.6)

    ax1.set_xticks(x)
    ax1.set_xticklabels(reg_labels)
    ax1.set_ylabel("Recall@8 (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("A. Recall@8 Under Transformer Anisotropy")
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=8.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(reg_labels)
    ax2.set_yscale("log")
    ax2.set_ylabel("Max Bucket Load (log scale, lower = less hot-spotting)")
    ax2.set_title("B. Worst-Case Bucket Hot-Spotting (N=25,000)")
    ax2.grid(True, axis="y", alpha=0.25)

    fig.suptitle("CRLEM-v2 CPU Geometric Ablation: SRHT + 3-Probe E8 vs. Baselines", fontweight="bold")
    plt.tight_layout()
    png_path = out_dir / "crlem_v2_cpu_ablation.png"
    fig.savefig(png_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"\n[OK] Saved {json_path.name} and {png_path.name}")


if __name__ == "__main__":
    main()
