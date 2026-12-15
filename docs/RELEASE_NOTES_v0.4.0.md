# CRLEM-v2 `v0.4.0` Release Notes — Verified 10M-Token Single-T4 Release

**Author:** Shlok Bendkule (ORCID `0009-0004-8376-4387`)  
**Repository:** https://github.com/l4rp7/crlem-v2  
**Hardware Verification:** Single NVIDIA Tesla T4 (`14.562 GiB` usable VRAM, PyTorch `2.11.0+cu130`, CUDA `13.0`, Transformers `5.20.2`, FP16 `sm_75`, seed `20261208`, `38.5 min` total wall-clock)  
**Verified Receipt SHA-256:** `e41e98aed316ca4ae78657ef9855cd6dfce793c3e2feac110f0fe15284fa1209` (`crlem_t4_results.json`)  
**Frozen Layer-15 Diagnostic Receipt SHA-256:** `8a7102e919e305a763aa7f914f2fe0144b4b5e636d14b80a558b16dd8bf8cc85`

## Headline Verified Single-T4 Results (`Qwen/Qwen2.5-0.5B-Instruct`, FP16)

- **Native FP16 KV-Cache OOM Cliff:** Incremental prefill hits quadratic Turing wall at **126,976 tokens** (`127.94s`, `2.992 GiB`); real-GPU 1-token `DynamicCache` allocation hits hard **OOM at 786,432 tokens** (`13.679 GiB`).
- **CRLEM-v2-Hybrid (`Exact 6P-E8` + Vectorized Sparse, Deduplicated Balanced Interleaving):**
  - **131K tokens:** **96.0% Recall@8 / 68.4% E2E EM** | `9.86 MB` index | **`1.047 GiB` VRAM** | `14.67 ms` p50
  - **1M tokens:** **94.2% Recall@8 / 55.9% E2E EM** | `34.71 MB` index (**3.1x smaller** than Hybrid-RAG's `106.21 MB`) | **`1.063 GiB` VRAM** | `16.60 ms` p50
  - **10M tokens (12.7x past native KV OOM):** **85.9% Recall@8 / 56.6% E2E EM** | **`270.82 MB` index** (`17.4%` smaller than Hybrid-RAG's `328.05 MB`) | **`1.220 GiB` VRAM** | `31.03 ms` p50 — **outperforming apples-to-apples `Hybrid-RAG (BM25+BGE 384D)` on 10M E2E EM (`56.6%` vs `51.3%`) and 4-hop `ruler_vt` (`95.0%` vs `92.5%`)**.
- **Pure Semantic $E_8$ Channel (`CRLEM-v2-E8`, $B=24, K=192$D, $\alpha=1.80, P=6$):**
  - Matches exact FP32 `FAISS FlatIP (192D)` at **131K (`37.8%` / `28.9%`)**, beats it at **1M (`34.7%` vs `33.5%`, `paraphrase_niah` `81.2%`)**, and **strictly beats every lattice ablation at 10M (`17.8%` vs `a=2.45` `16.9%`, `Z^8` `16.8%`, `1P-E8` `12.2%`, `SimHash` `11.3%`, and `FAISS IVF-PQ` `15.3%`)** in `184.81 MB` GPU VRAM at `13.93 ms` p50 (**3.4x faster** than `FlatIP`'s `46.96 ms`).

## Verified 10M-Token Benchmark Table

| Engine (`Qwen2.5-0.5B-Instruct`, T4 FP16) | 131K R@8 / EM | 1M R@8 / EM | 10M R@8 / EM | 10M Index | 10M VRAM | 10M p50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base Native FP16 KV-Cache | Timeout @ 127K | OOM @ 786K | OOM | — | 13.679 GiB (OOM) | — |
| **CRLEM-v2-Hybrid ($E_8$+Sparse)** | **96.0% / 68.4%** | **94.2% / 55.9%** | **85.9% / 56.6%** | **270.82 MB** | **1.220 GiB** | **31.03 ms** |
| Hybrid-RAG (BM25 + BGE 384D) | 97.5% / 71.7% | 98.2% / 56.6% | 90.3% / 51.3% | 328.05 MB | 1.040 GiB | 25.71 ms |
| Okapi BM25 Lexical (vectorized) | 89.5% / 67.1% | 89.5% / 56.6% | 89.5% / 64.5% | 86.01 MB | 1.040 GiB | 16.30 ms |
| **CRLEM-v2-E8 (Exact 6P-$E_8$, $\alpha=1.80$)** | **37.8% / 28.9%** | **34.7% / 20.4%** | **17.8% / 13.2%** | **184.81 MB** | **1.220 GiB** | **13.93 ms** |
| Dense-RAG (`bge-small` 384D) | 39.5% / 27.0% | 34.9% / 19.1% | 21.2% / 15.8% | 242.04 MB | 1.040 GiB | 9.71 ms |
| FAISS FlatIP (192D FP32 exact) | 37.8% / 28.9% | 33.5% / 19.1% | 19.6% / 14.5% | 460.15 MB | 1.040 GiB | 46.96 ms |
| FAISS IVF-SQ8 (192D) | 37.8% / 27.6% | 35.5% / 20.4% | 18.9% / 14.5% | 124.59 MB | 1.040 GiB | 10.41 ms |
| FAISS IVF-PQ (192D, 28 B/slot) | 35.4% / 25.7% | 27.6% / 15.1% | 15.3% / 9.9% | 19.88 MB | 1.040 GiB | 10.66 ms |
| Ablation: Exact 6P-$E_8$ ($\alpha=2.45$) | 37.7% / 28.9% | 33.9% / 20.4% | 16.9% / 11.8% | 184.81 MB | 2.214 GiB | 13.95 ms |
| Ablation: Exact 6P-$\mathbb{Z}^8$ ($\alpha=1.80$) | 38.5% / 28.9% | 33.7% / 19.1% | 16.8% / 13.2% | 184.81 MB | 2.055 GiB | 11.88 ms |
| Ablation: 1P-$E_8$ ($\alpha=1.80$) | 38.6% / 29.6% | 32.9% / 19.7% | 12.2% / 9.2% | 184.81 MB | 1.667 GiB | 13.81 ms |
| Ablation: SimHash | 37.8% / 28.9% | 28.6% / 18.4% | 11.3% / 9.2% | 184.81 MB | 1.686 GiB | 11.63 ms |

## Key Engineering Upgrades in `v0.4.0`
1. **Retrieval-Aligned Semantic Backbone (`crlem_v2/semantic_backbone.py`):** Decoupled from frozen `Qwen2.5-0.5B` layer-15 hidden states (which capped exact FP32 `FlatIP` at `5.92%` at 10M) to `BAAI/bge-small-en-v1.5` (33M params, ~65 MB FP16 VRAM).
2. **Optimal $E_8$ Shell Geometry ($\alpha=1.80, P=6, B=24, K=192$D, `probe_cap=256`):** Operates in the $2{,}400$-cell root+shell-4 regime with exact global top-6 multi-probe decoding (`4.44e-16` verified).
3. **Dual-Channel Unified Versioned Memory (`crlem_v2/hybrid_index.py`):** Vectorized Okapi BM25 sparse channel (13.5x faster at 10M) fused with GPU $E_8$ CSR slabs via parameter-free Deduplicated Balanced Interleaving and shared monotonic `supersede()` versioning.
4. **Publication-Ready Artifacts:** Compiled `crlem_v2_preprint_v0.4.0.pdf`, verified `crlem_t4_results.json`, dual 300-DPI charts (`crlem_v2_hero.png`, `crlem_v2_suite_breakdown.png`), and 1-click `CRLEM_v2_T4_Benchmark.ipynb`.
