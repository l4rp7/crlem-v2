#!/usr/bin/env python3
"""
CRLEM-v2 v0.4.0 Publication-Grade Chart Generator (reads crlem_t4_results.json).
Generates:
  1. 3-Panel Hero Chart (`crlem_v2_hero.png`):
     - Panel A: Retrieval Recall@8 vs. Context Length
     - Panel B: End-to-End LLM Exact Match vs. Context Length
     - Panel C: Peak T4 GPU VRAM vs. Context Length + Native FP16 KV-Cache OOM Cliff
  2. Per-Suite Breakdown Chart (`crlem_v2_suite_breakdown.png`):
     - Top: Per-suite Retrieval Recall@8 (%) at largest completed scale
     - Bottom: Per-suite End-to-End LLM Exact Match (%) at largest completed scale
"""
import argparse
import hashlib
import json
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ENGINE_STYLES = {
    "CRLEM-v2-Hybrid (E8+Sparse)": ("#0072B2", "o", "-", 3.0),
    "Hybrid-RAG (BM25+BGE 384D)": ("#D55E00", "s", "--", 2.2),
    "CRLEM-v2-E8 (Exact 6P-E8)": ("#009E73", "o", "-", 2.3),
    "CRLEM-v2-E8 (Exact 3P-E8)": ("#009E73", "o", "-", 2.3),
    "FAISS FlatIP (192D exact)": ("#0F766E", "D", "--", 1.8),
    "FAISS IVF-SQ8 (192D)": ("#E69F00", "s", "-", 1.8),
    "FAISS IVF-PQ (192D, 28B)": ("#CC79A7", "^", "--", 1.7),
    "CRLEM-v2 (Exact 3P-E8)": ("#0072B2", "o", "-", 2.8),
    "Dense-RAG (bge-small 384D)": ("#8B5CF6", "P", "-", 2.0),
    "Dense-RAG (bge-small)": ("#8B5CF6", "P", "-", 2.0),
    "BM25 Okapi Lexical": ("#475569", "v", "-", 2.0),
    "FAISS FlatIP (128D exact)": ("#0F766E", "D", "--", 1.8),
    "FAISS FlatIP (260B)": ("#009E73", "D", "-", 1.9),
    "FAISS IVF-SQ8 (128D)": ("#E69F00", "s", "-", 1.8),
    "FAISS IVF-SQ8 (76B)": ("#E69F00", "s", "-", 2.0),
    "FAISS IVF-PQ (128D, 28B)": ("#CC79A7", "^", "--", 1.7),
    "FAISS IVF-PQ (28B)": ("#CC79A7", "^", "--", 1.8),
    "Ablation 3P-E8 (a=2.0)": ("#1D4ED8", "o", "--", 1.6),
    "Ablation Exact 3P-Z8": ("#56B4E9", "o", ":", 1.5),
    "Ablation 1P-E8": ("#0EA5E9", "x", ":", 1.4),
    "Ablation SimHash": ("#94A3B8", "x", ":", 1.4),
}

SUITE_LABELS = {
    "niah": "NIAH",
    "paraphrase_niah": "Paraphrase\n(0-Overlap)",
    "ruler_mk": "RULER\nMK",
    "ruler_mv": "RULER\nMV",
    "ruler_vt": "RULER\nVT (4-Hop)",
    "near_collision": "Near-\nCollision",
    "key_overwrite_autonomous": "Overwrite\n(Auton.)",
    "key_overwrite_tombstoned": "Overwrite\n(Tombst.)",
}


def plot_hero(receipt_path: Path, out_path: Path, suite_out_path: Optional[Path] = None) -> None:
    raw = receipt_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()[:12]
    receipt = json.loads(raw.decode("utf-8"))
    results = receipt.get("results", [])
    oom = receipt.get("base_kv_oom_sweep") or {}

    if not results:
        raise ValueError(f"No engine results found in {receipt_path}")

    plt.rcParams.update({"font.size": 10.2, "axes.grid": True, "grid.alpha": 0.25})
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.2, 6.0), dpi=300)

    seen_engines = []
    for r in results:
        if r["engine"] not in seen_engines and not r["engine"].startswith("Ablation "):
            seen_engines.append(r["engine"])

    for eng in seen_engines:
        rows = sorted([r for r in results if r["engine"] == eng], key=lambda x: x["scale"])
        if not rows:
            continue
        col, mk, ls, lw = ENGINE_STYLES.get(eng, ("#334155", "o", "-", 1.5))
        xs = [r["scale"] for r in rows]
        ax1.plot(xs, [r["overall_recall"] for r in rows], marker=mk, ls=ls, lw=lw, color=col, label=eng)
        ax2.plot(xs, [r["overall_em"] for r in rows], marker=mk, ls=ls, lw=lw, color=col, label=eng)
        ax3.plot(xs, [r["peak_vram_gib"] for r in rows], marker=mk, ls=ls, lw=lw, color=col, label=eng)

    ok_kv = [r for r in oom.get("sweep", []) if r.get("status") == "OK"]
    if ok_kv:
        ax3.plot(
            [r["tokens"] for r in ok_kv],
            [r["peak_vram_gib"] for r in ok_kv],
            marker="x",
            ls="--",
            lw=2.3,
            color="#B91C1C",
            label="Base KV-Cache (OK -> OOM)",
        )
    if oom.get("oom_first_hit"):
        ax3.axvline(oom["oom_first_hit"], color="#B91C1C", ls=":", lw=1.8, alpha=0.9)
        ax3.text(
            oom["oom_first_hit"] * 1.15,
            14.6,
            f"OOM Cliff\n({oom['oom_first_hit']//1000:,}K tok)",
            color="#B91C1C",
            ha="left",
            va="top",
            fontsize=9,
            fontweight="bold",
        )

    ax3.axhline(4.0, color="#0F172A", ls="-.", lw=1.5, label="4.0 GiB Consumer Ceiling")
    for ax in (ax1, ax2, ax3):
        ax.set_xscale("log")
        ax.set_xlabel("Context Length (Tokens, log scale)")
    ax1.set_title("A. Retrieval Recall@8")
    ax1.set_ylabel("Overall Recall@8 (%)")
    ax1.set_ylim(0, 105)
    ax1.legend(loc="center left", fontsize=7.8)

    ax2.set_title("B. End-to-End LLM Exact Match")
    ax2.set_ylabel("Overall Exact Match (%)")
    ax2.set_ylim(0, 105)
    ax2.legend(loc="center left", fontsize=7.8)

    ax3.set_title("C. Peak T4 GPU VRAM")
    ax3.set_ylabel("Peak GPU VRAM (GiB)")
    ax3.set_ylim(0, 16.5)
    ax3.legend(loc="upper left", fontsize=7.8)

    ver = receipt.get("meta", {}).get("version", "v0.4.0")
    fig.suptitle(
        f"CRLEM-v2 ({ver}) on Qwen2.5-0.5B-Instruct (T4 FP16 | receipt sha256={sha})",
        fontweight="bold",
        fontsize=12.5,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"[OK] Saved {out_path} (sha256={sha})")

    if suite_out_path is not None:
        plot_suite_breakdown(receipt, sha, suite_out_path)


def plot_suite_breakdown(receipt: dict, sha: str, out_path: Path) -> None:
    results = receipt.get("results", [])
    max_scale = max(r["scale"] for r in results)
    preferred = [
        "CRLEM-v2-Hybrid (E8+Sparse)",
        "Hybrid-RAG (BM25+BGE 384D)",
        "BM25 Okapi Lexical",
        "CRLEM-v2-E8 (Exact 6P-E8)",
        "Dense-RAG (bge-small 384D)",
        "FAISS FlatIP (192D exact)",
    ]
    by_name = {r["engine"]: r for r in results if r["scale"] == max_scale}
    scale_rows = [by_name[n] for n in preferred if n in by_name]
    if not scale_rows:
        scale_rows = [r for r in results if r["scale"] == max_scale and not r["engine"].startswith("Ablation ")]

    suite_order = [
        s for s in [
            "niah",
            "paraphrase_niah",
            "ruler_mk",
            "ruler_mv",
            "ruler_vt",
            "near_collision",
            "key_overwrite_autonomous",
            "key_overwrite_tombstoned",
        ]
        if any(s in r.get("suites", {}) for r in scale_rows)
    ]
    if not suite_order:
        return

    n_suites = len(suite_order)
    n_eng = len(scale_rows)
    x = np.arange(n_suites)
    width = 0.84 / max(1, n_eng)

    fig, (ax_r, ax_e) = plt.subplots(2, 1, figsize=(15.0, 8.4), dpi=300, sharex=True)
    for idx, row in enumerate(scale_rows):
        eng = row["engine"]
        col = ENGINE_STYLES.get(eng, ("#334155",))[0]
        offset = (idx - (n_eng - 1) / 2.0) * width
        rec_vals = [row["suites"].get(s, {}).get("recall", 0.0) for s in suite_order]
        em_vals = [row["suites"].get(s, {}).get("em", 0.0) for s in suite_order]
        ax_r.bar(x + offset, rec_vals, width=width * 0.92, color=col, label=eng, alpha=0.92)
        ax_e.bar(x + offset, em_vals, width=width * 0.92, color=col, label=eng, alpha=0.92)

    ax_r.set_title(f"A. Per-Suite Retrieval Recall@8 (%) at {max_scale // 1000:,}K Tokens", fontweight="bold")
    ax_r.set_ylabel("Recall@8 (%)")
    ax_r.set_ylim(0, 108)
    ax_r.legend(loc="lower center", bbox_to_anchor=(0.5, 1.13), ncol=min(3, n_eng), fontsize=8.8, frameon=True, framealpha=0.95)

    ax_e.set_title(f"B. Per-Suite End-to-End LLM Exact Match (%) at {max_scale // 1000:,}K Tokens", fontweight="bold")
    ax_e.set_ylabel("Exact Match (%)")
    ax_e.set_ylim(0, 112)
    ax_e.set_xticks(x)
    ax_e.set_xticklabels([SUITE_LABELS.get(s, s) for s in suite_order], fontsize=9.5)

    ver = receipt.get("meta", {}).get("version", "v0.4.0")
    fig.suptitle(
        f"CRLEM-v2 ({ver}) Per-Suite Breakdown @ {max_scale // 1000:,}K Tokens (receipt sha256={sha})",
        fontweight="bold",
        fontsize=12.5,
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"[OK] Saved {out_path} (sha256={sha})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--receipt", type=Path, default=Path("crlem_t4_results.json"))
    p.add_argument("--out", type=Path, default=Path("crlem_v2_hero.png"))
    p.add_argument("--suite-out", type=Path, default=Path("crlem_v2_suite_breakdown.png"))
    a = p.parse_args()
    plot_hero(a.receipt, a.out, a.suite_out)
