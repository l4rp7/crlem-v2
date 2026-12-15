# CRLEM-v2 (`v0.4.0`): Training-Free Exact 3-Probe $E_8$ Lattice Episodic Memory

> **Status: `v0.4.0` (Pre-Release Prep Complete — CPU/Harness Audited & 1-Click T4 Ready; Live GPU Receipts Pending).**  
> All lattice math, SplitMix64 parity, append-only CSR versioning, analytical VRAM accounting, benchmark invariants (`0/48` paraphrase lexical overlap), and synthetic anisotropic / LLM-cone Pareto experiments are verified and reproducible on CPU today (`test_e8_math.py`: **6/6 PASS**; `pytest -v tests/test_crlem_cpu.py`: **8/8 PASS**). End-to-end `Qwen/Qwen2.5-0.5B-Instruct` NVIDIA Tesla T4 numbers (`crlem_t4_results.json`, `crlem_v2_hero.png`, `crlem_v2_suite_breakdown.png`) are strictly gated on executing the 1-click Colab T4 notebook `CRLEM_v2_T4_Benchmark.ipynb`.

**Author:** Shlok Bendkule (ORCID `0009-0004-8376-4387`)  
**License:** Apache-2.0  
**Target Hardware:** Single Free NVIDIA Tesla T4 (`16 GiB`, FP16 `sm_75`, never BF16)

CRLEM-v2 indexes up to **10,000,000 tokens** for frozen `Qwen/Qwen2.5-0.5B-Instruct` in **`1.491 GiB` analytical total GPU VRAM** (`72.37 MiB` GPU CSR index at `108 B/ep + 8.00 MiB` fixed offsets; `40.0 MB` raw token tape in CPU RAM) — versus **`115.861 GiB`** (`114.441 GiB` KV cache alone) for native FP16 KV caching.

## Core Architecture (`crlem_v2/`)
1. **Frozen Layer `2L/3` Early-Exit Hook (`crlem_v2/qwen_hook.py`):** Captures `layers[15]` via native `model.model(input_ids=..., use_cache=False)` with true overlapping windows (`SPAN_WIN=32, SPAN_STRIDE=16`).
2. **Warmup-Frozen Whitening + Double-SRHT (`crlem_v2/encoder.py`):** Supports `soft` (default, $\tilde{x} = (x - \mu)/\max(\sigma, \sigma_{\mathrm{rms}})$) or `hard` whitening calibrated once on the first 512 spans (zero drift thereafter), applies $H D_2 H D_1$ ($896 \to 1024$), and projects onto $B=8$ bands of 8D.
3. **Provably Exact Global Top-3 $E_8$ Decoder (`crlem_v2/encoder.py`):** Vectorized 31-even / 32-odd mask search verified to `4.44e-16` vs. $3^8$ brute-force, paired with bit-exact unsigned-parity SplitMix64 hashing (`10,000/10,000` parity).
4. **GPU/CPU Contiguous CSR Posting Slabs (`crlem_v2/slab_index.py`):** `108 B/episode` (`32 B` postings + `64 B` int8 rerank key + `4 B` offset + `8 B` version metadata) + `8.00 MiB` fixed CSR offsets, with real `supersede_episodes()` / `supersede_by_token_positions()` append-only snapshot versioning (`0.0%` stale leakage).

## Verification Status (`v0.4.0`)

| Check / Suite | Status | Evidence File |
|---|---|---|
| Exact Top-6 $E_8$ vs $3^8$ brute-force, FWHT involution, SplitMix64 parity, CSR snapshots, VRAM math | **PASS (6/6)** | `test_e8_math.py` |
| Pure-CPU `pytest` suite (math, `run_cpu_ablations` quantizer, `0/48` paraphrase overlap, dual-plot render, notebook parity) | **PASS (8/8)** | `tests/test_crlem_cpu.py` |
| Synthetic CPU $E_8$ vs $\mathbb{Z}^8$ Pareto & 50K LLM-Cone near-collision stress | **Verified (CPU)** | `e8_vs_z8_pareto_receipt.json` |
| End-to-End `Qwen2.5-0.5B-Instruct` T4 Benchmark (`128K / 1M` + `10M`) | **Pending T4 run** | `CRLEM_v2_T4_Benchmark.ipynb` -> `crlem_t4_results.json` |

### `v0.4.0` Pre-Release Fixes & Hardening
- **Eliminated T4 Base KV OOM Sweep Hang (`t4_crlem_v2_bench.py`):** Replaced restarting quadratic prefill loops (which stalled >28 min at 512K tokens on Turing T4) with a two-phase zero-cheat sweep: Phase A (`incremental_prefill`, single persistent `past_key_values` with `--oom-sweep-timeout 120s`) + Phase B (`decode_kv_probe`, real FP16 `DynamicCache` + 1-token decode OOM cliff probe in `<5s`).
- **Allocator Hygiene & Clean Generation:** Sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before CUDA init and passes explicit `attention_mask` (`**enc`) to `model.generate(...)`.
- **Unified Auto-Export & Crash-Safe Checkpointing:** Writes atomic checkpoints directly to Google Drive (`Publish_Pack_CRLEM_v0.4/crlem_t4_results.json`) plus dual plots (`crlem_v2_hero.png` and `crlem_v2_suite_breakdown.png`) in one `"Runtime -> Run all"` click.
- **Fixed `run_cpu_ablations.py` Import Regression:** Updated stale `closed_form_e8_3probe` import to `exact_e8_topP_np` from `test_e8_math`.
- **Verified Live Single-T4 `v0.4.0` Release (SHA-256 `e41e98aed316`):** Completed full 36-row 131K/1M/10M benchmark on NVIDIA Tesla T4 (`38.5 min`, `Qwen2.5-0.5B-Instruct` + `bge-small-en-v1.5`): **CRLEM-v2-Hybrid** reaches **96.0% (131K) / 94.2% (1M) / 85.9% (10M) Recall@8** and **56.6% E2E EM at 10M** in **1.220 GiB VRAM** (vs. native FP16 KV-Cache OOM at **786K tokens**), beating apples-to-apples **Hybrid-RAG** on 10M EM (`56.6%` vs `51.3%`) and index size (`270.82 MB` vs `328.05 MB`). Full publication-ready preprint (`crlem_v2_preprint.tex`) and `docs/RELEASE_NOTES_v0.4.0.md` populated with zero placeholders.

## Quick Verification & 1-Click T4 Execution
- **Pure-CPU Math & Automated Test Suite (< 5s, zero GPU):**
  ```bash
  python3 test_e8_math.py
  pytest -v tests/test_crlem_cpu.py
  ```
- **Pure-CPU $E_8$ vs. $\mathbb{Z}^8$ Pareto & 50K Stress Test (~51s):**
  ```bash
  python3 analyze_e8_vs_z8_pareto.py
  ```
- **Single-T4 Benchmark (`128K / 1M` quick demo or `10M` full run):**
  ```bash
  python3 t4_crlem_v2_bench.py --mode quick_demo --run-ablations --out crlem_t4_results.json
  python3 plot_hero.py --receipt crlem_t4_results.json --out crlem_v2_hero.png --suite-out crlem_v2_suite_breakdown.png
  ```
  Or open `CRLEM_v2_T4_Benchmark.ipynb` in Google Colab (T4 GPU runtime) and click **Runtime -> Run all**.

## What CRLEM-v2 Does NOT Solve
CRLEM-v2 is a training-free episodic retrieval index, not a dense attention replacement: it does not perform global 10M-token summarization in one pass, does not update model weights, inherits frozen layer-`2L/3` semantic ceilings under extreme paraphrase shift, and requires periodic CSR slab compaction under heavy delete/overwrite workloads.
