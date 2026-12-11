# CRLEM-v2 (`v0.3.1-alpha`): Training-Free Exact 3-Probe $E_8$ Lattice Episodic Memory

> **Status: `v0.3-alpha` (CPU-verified core & audit-hardened T4 harness; GPU LLM receipts pending).**  
> All lattice math, SplitMix64 parity, append-only CSR versioning, analytical VRAM accounting, and synthetic anisotropic / LLM-cone Pareto experiments are verified and reproducible on CPU today. End-to-end `Qwen/Qwen2.5-0.5B-Instruct` T4 GPU numbers (`t4_crlem_v2_receipt.json` and `crlem_v2_hero.png`) are pre-registered and pending execution of `CRLEM_v2_T4_Benchmark.ipynb`.

**Author:** Shlok Bendkule (ORCID `0009-0004-8376-4387`)  
**License:** Apache-2.0  
**Target Hardware:** Single Free NVIDIA Tesla T4 (`16 GiB`, FP16 `sm_75`, never BF16)

CRLEM-v2 indexes up to **10,000,000 tokens** for frozen `Qwen/Qwen2.5-0.5B-Instruct` in **`1.491 GiB` analytical total GPU VRAM** (`72.37 MiB` GPU CSR index at `108 B/ep + 8.00 MiB` fixed offsets; `40 MB` raw token tape in CPU RAM) — versus **`115.861 GiB`** (`114.44 GiB` KV cache alone) for native FP16 KV caching.

## Core Architecture (`crlem_v2/`)
1. **Frozen Layer `2L/3` Early-Exit Hook (`crlem_v2/qwen_hook.py`):** Captures `layers[15]` via native `model.model(input_ids=..., use_cache=False)` with true overlapping windows (`SPAN_WIN=32, SPAN_STRIDE=16`).
2. **Warmup-Frozen Whitening + Double-SRHT (`crlem_v2/encoder.py`):** Supports `soft` (default, $\tilde{x} = (x - \mu)/\max(\sigma, \sigma_{\mathrm{rms}})$) or `hard` whitening calibrated once on the first 512 spans (zero drift thereafter), applies $H D_2 H D_1$ ($896 \to 1024$), and projects onto $B=8$ bands of 8D.
3. **Provably Exact Global Top-3 $E_8$ Decoder (`crlem_v2/encoder.py`):** Vectorized 31-even / 32-odd mask search verified to `4.44e-16` vs. $3^8$ brute-force, paired with bit-exact unsigned-parity SplitMix64 hashing.
4. **GPU/CPU Contiguous CSR Posting Slabs (`crlem_v2/slab_index.py`):** `108 B/episode` (`32 B` postings + `64 B` int8 rerank key + `4 B` offset + `8 B` version metadata) + `8.00 MiB` fixed CSR offsets, with real `supersede_episodes()` / `supersede_by_token_positions()` append-only snapshot versioning (`0.0%` stale leakage).

## Verification Status (`v0.3.1-alpha`)

| Check / Suite | Status | Evidence File |
|---|---|---|
| Exact Top-6 $E_8$ vs $3^8$ brute-force, FWHT involution, SplitMix64 parity, CSR snapshots, VRAM math | **PASS (6/6)** | `test_e8_math.py` |
| Synthetic CPU $E_8$ vs $\mathbb{Z}^8$ Pareto & 50K LLM-Cone near-collision stress | **Verified (CPU)** | `e8_vs_z8_pareto_receipt.json` |
| End-to-End `Qwen2.5-0.5B-Instruct` T4 Benchmark (`128K / 1M / 10M`) | **Pending T4 run** | `CRLEM_v2_T4_Benchmark.ipynb` |

### `v0.3.1-alpha` Benchmark Fairness Hardening
- **Symmetric Dual-Protocol `key_overwrite`:** Every engine (CRLEM-v2, FAISS IVF-SQ8, IVF-PQ, FlatIP, Okapi BM25, Dense-RAG) is evaluated on both `key_overwrite_autonomous` (zero oracle tombstones, stream-only `recency_dedup=True`) and `key_overwrite_tombstoned` (identical API-level tombstones across all engines).
- **True Zero-Lexical-Overlap `paraphrase_niah`:** Replaces verbatim alphanumeric `{tag}` tokens with 48 globally unique `(domain, region)` synonym pairs verified to have zero content-word overlap under Okapi BM25 tokenization.
- **Live `alpha=2.0` vs `alpha=2.45` Ablation:** Because synthetic 50K LLM-Cone tests showed `alpha=2.45` eliminates root collapse (`0.00%`) while `alpha=2.0` scored higher Latest-v5 R@8 (`93.25%` vs `84.25%`), `--run-ablations` directly benchmarks both on real `Qwen2.5-0.5B-Instruct` layer-15 hidden states.

## Quick Verification & T4 Execution
- **Pure-CPU Math & Versioning Test (< 5s, zero GPU):**
  ```bash
  python3 test_e8_math.py
  ```
- **Pure-CPU $E_8$ vs. $\mathbb{Z}^8$ Pareto & 50K Stress Test (~51s):**
  ```bash
  python3 analyze_e8_vs_z8_pareto.py
  ```
- **Single-T4 Benchmark (`128K / 1M` quick demo or `10M` full run):**
  ```bash
  python3 t4_crlem_v2_bench.py --mode quick_demo --run-ablations --out t4_crlem_v2_receipt.json
  python3 plot_hero.py --receipt t4_crlem_v2_receipt.json --out crlem_v2_hero.png
  ```
  Or open `CRLEM_v2_T4_Benchmark.ipynb` directly in Google Colab (T4 runtime).

## What CRLEM-v2 Does NOT Solve
CRLEM-v2 is a training-free episodic retrieval index, not a dense attention replacement: it does not perform global 10M-token summarization in one pass, does not update model weights, inherits frozen layer-`2L/3` semantic ceilings under extreme paraphrase shift, and requires periodic CSR slab compaction under heavy delete/overwrite workloads.
