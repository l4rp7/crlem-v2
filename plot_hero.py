#!/usr/bin/env python3
"""
CRLEM-v2 v0.3 Publication-Grade 3-Panel Hero Chart Generator (reads t4_crlem_v2_receipt.json).
Fixes P2-A1:
  - Filters KV-cache OOM sweep strictly to `status == "OK"` points before plotting (no OOM cliff dip)
  - Displays Retrieval Recall@8 (Panel A), End-to-End LLM Exact Match (Panel B), and Peak VRAM (Panel C)
  - Renders all engines including FAISS IVF-SQ8, Dense-RAG, BM25, and Z^8/SimHash ablations when present
"""
import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_hero(receipt_path: Path, out_path: Path) -> None:
    raw = receipt_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()[:12]
    receipt = json.loads(raw.decode("utf-8"))
    results = receipt["results"]
    oom = receipt.get("base_kv_oom_sweep") or {}

    plt.rcParams.update({"font.size": 10.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.8), dpi=300)

    styles = {
        "CRLEM-v2 (Exact 3P-E8)": ("#0072B2", "o", "-", 2.8),
        "CRLEM-v2 (E8)": ("#0072B2", "o", "-", 2.8),
        "FAISS IVF-SQ8 (76B)": ("#E69F00", "s", "-", 2.0),
        "FAISS IVF-PQ (28B)": ("#CC79A7", "^", "--", 1.8),
        "FAISS IVF-PQ 32B": ("#CC79A7", "^", "--", 1.8),
        "FAISS FlatIP (260B)": ("#009E73", "D", "-", 1.9),
        "FAISS FlatIP": ("#009E73", "D", "-", 1.9),
        "BM25 Okapi Lexical": ("#475569", "v", "-", 1.9),
        "BM25 Lexical": ("#475569", "v", "-", 1.9),
        "Dense-RAG (bge-small)": ("#8B5CF6", "P", "-", 2.0),
        "Ablation 3P-E8 (a=2.0)": ("#1D4ED8", "o", "--", 1.8),
        "Ablation Exact 3P-Z8": ("#56B4E9", "o", ":", 1.6),
        "Ablation 1P-E8": ("#0EA5E9", "x", ":", 1.5),
        "Ablation SimHash": ("#94A3B8", "x", ":", 1.5),
    }

    seen_engines = []
    for r in results:
        if r["engine"] not in seen_engines:
            seen_engines.append(r["engine"])

    for eng in seen_engines:
        rows = sorted([r for r in results if r["engine"] == eng], key=lambda x: x["scale"])
        if not rows:
            continue
        col, mk, ls, lw = styles.get(eng, ("#334155", "o", "-", 1.5))
        xs = [r["scale"] for r in rows]
        ax1.plot(xs, [r["overall_recall"] for r in rows], marker=mk, ls=ls, lw=lw, color=col, label=eng)
        ax2.plot(xs, [r["overall_em"] for r in rows], marker=mk, ls=ls, lw=lw, color=col, label=eng)
        ax3.plot(xs, [r["peak_vram_gib"] for r in rows], marker=mk, ls=ls, lw=lw, color=col, label=eng)

    # Filter strictly to OK rows so OOM failed-allocation peak VRAM never creates a downward dip!
    ok_kv = [r for r in oom.get("sweep", []) if r.get("status") == "OK"]
    if ok_kv:
        ax3.plot(
            [r["tokens"] for r in ok_kv],
            [r["peak_vram_gib"] for r in ok_kv],
            marker="x", ls="--", lw=2.3, color="#D55E00", label="Base KV-Cache (OK -> OOM)",
        )
    if oom.get("oom_first_hit"):
        ax3.axvline(oom["oom_first_hit"], color="#D55E00", ls=":", lw=1.8, alpha=0.9)
        ax3.text(
            oom["oom_first_hit"] * 0.92,
            14.8,
            f"OOM Cliff\n({oom['oom_first_hit']//1000:,}K tok)",
            color="#D55E00",
            ha="right",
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
    ax1.legend(loc="lower left", fontsize=8)

    ax2.set_title("B. End-to-End LLM Exact Match")
    ax2.set_ylabel("Overall Exact Match (%)")
    ax2.set_ylim(0, 105)
    ax2.legend(loc="lower left", fontsize=8)

    ax3.set_title("C. Peak T4 GPU VRAM")
    ax3.set_ylabel("Peak GPU VRAM (GiB)")
    ax3.set_ylim(0, 16.5)
    ax3.legend(loc="upper left", fontsize=8)

    ver = receipt.get("meta", {}).get("version", "v0.3")
    fig.suptitle(
        f"CRLEM-v2 ({ver}) on Qwen2.5-0.5B-Instruct (T4 FP16 | receipt sha256={sha})",
        fontweight="bold",
        fontsize=12.5,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"[OK] Saved {out_path} (sha256={sha})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--receipt", type=Path, default=Path("t4_crlem_v2_receipt.json"))
    p.add_argument("--out", type=Path, default=Path("crlem_v2_hero.png"))
    a = p.parse_args()
    plot_hero(a.receipt, a.out)
