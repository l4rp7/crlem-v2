# CRLEM-v2 `v0.4.0` Release Notes (Pre-Release Draft)

> **Release Gate Notice:** This release draft is pre-built and audited on CPU. Cutting the final `v0.4.0` Git tag and triggering Zenodo DOI archival remain **strictly gated** on ingesting a real, verified NVIDIA Tesla T4 execution receipt (`crlem_t4_results.json`) from `CRLEM_v2_T4_Benchmark.ipynb`. All live GPU cells below contain explicit `[INSERT_T4_RESULTS]` placeholders — zero synthetic or extrapolated GPU metrics are included.

**Author:** Shlok Bendkule (ORCID: `0009-0004-8376-4387`)  
**Repository:** https://github.com/l4rp7/crlem-v2  
**License:** Apache-2.0  
**Preprint Target:** SSRN / Preprints.org / Figshare (`crlem_v2_preprint.tex`)  
**Verified Receipt SHA-256:** `[INSERT_T4_RESULTS]`

---

## Executive Summary

**CRLEM-v2 (`v0.4.0`)** is a training-free, zero-drift episodic memory engine for frozen transformers (`Qwen/Qwen2.5-0.5B-Instruct`, FP16 `sm_75`) combining early-exit layer `2L/3` (`layers[15]`) extraction, overlapping RMS-normalized window pooling (`W=32, S=16`), warmup-frozen `SoftWhiten512`, Double-SRHT (`H D_2 H D_1`), per-band $L_2$ normalization at shell radius $\alpha = 2.45 > 3/\sqrt{2}$, a provably exact global **3-probe $E_8$ Gosset lattice decoder**, unsigned-parity SplitMix64 hashing, and GPU-coalesced append-only versioned CSR posting-list slabs (`108 B/episode + 8.00 MiB` fixed offsets; `40 MB` raw token tape in CPU RAM).

Analytically, CRLEM-v2 indexes **10,000,000 tokens** in **`1.491 GiB` total GPU VRAM** (`72.37 MiB` index) versus **`115.861 GiB`** (`114.441 GiB` KV cache alone) for native FP16 KV caching on `Qwen2.5-0.5B-Instruct`.

On live single-T4 (`16 GiB`, FP16) hardware across the zero-cheat `FineWeb-Edu` 7-suite evaluation (`crlem_t4_results.json`):
- **Native FP16 KV-Cache OOM Cliff:** `[INSERT_T4_RESULTS]`
- **CRLEM-v2 (`Exact 3P-E8`, $\alpha=2.45$) @ 1M Tokens:** Recall@8 = `[INSERT_T4_RESULTS]`, E2E EM = `[INSERT_T4_RESULTS]`, Peak VRAM = `[INSERT_T4_RESULTS]`, p50 = `[INSERT_T4_RESULTS]`
- **CRLEM-v2 (`Exact 3P-E8`, $\alpha=2.45$) @ 10M Tokens:** Recall@8 = `[INSERT_T4_RESULTS]`, E2E EM = `[INSERT_T4_RESULTS]`, Peak VRAM = `[INSERT_T4_RESULTS]`, p50 = `[INSERT_T4_RESULTS]`

---

## What Changed Since `v0.3.1-alpha`

### 1. Critical Single-T4 Harness & OOM-Sweep Hardening (`t4_crlem_v2_bench.py`)
- **Fixed Turing (`sm_75`) KV-Cache OOM Sweep Hang:** Live T4 telemetry on `v0.3.1-alpha` showed that restarting native FP16 `DynamicCache` prefill from token `0` at every sweep milestone caused severe `CUDACachingAllocator` fragmentation and quadratic $O(N^2)$ stalls (>40 minutes before reaching CRLEM-v2). `v0.4.0` replaces this with:
  1. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` set prior to CUDA initialization.
  2. **Phase A (`incremental_prefill`):** Single persistent `past_key_values` sweep across checkpoints with a configurable `--oom-sweep-timeout` wall-clock cap (`120s` default) that cleanly records the quadratic prefill ceiling.
  3. **Phase B (`decode_kv_probe`):** Fast (<5s) real-GPU FP16 `DynamicCache` allocation + 1-token causal decode step to verify the exact hardware T4 OOM cliff without wasting GPU hours.
- **Clean Generation & Live Checkpointing:** Added explicit `attention_mask` forwarding to `model.generate(**enc, ...)` (eliminating per-query `transformers 4.57` warnings), atomic `.tmp -> os.replace` incremental JSON flushing to `crlem_t4_results.json` after each engine, and live `--drive-out-dir` checkpoint mirroring.
- **Rich Receipt Metadata:** Embedded UTC timestamp, PyTorch/CUDA/Transformers versions, total GPU VRAM, and author/ORCID provenance in `crlem_t4_results.json`.

### 2. 1-Click Colab T4 Reproducibility & Dual Publication Plots (`CRLEM_v2_T4_Benchmark.ipynb`, `plot_hero.py`)
- **True 1-Click Execution:** Added deterministic single-source notebook builder (`scripts/build_colab_notebook.py`) with Google Drive auto-mount in Cell 1 and automatic export of `crlem_t4_results.json`, `crlem_v2_hero.png`, and `crlem_v2_suite_breakdown.png` to `MyDrive/Publish_Pack_CRLEM_v0.4/` (plus timestamped archive snapshots).
- **Per-Suite Breakdown Chart:** Upgraded `plot_hero.py` to emit both the 3-panel hero figure (`crlem_v2_hero.png`) and a 2-panel per-suite Recall@8 & E2E EM comparison figure (`crlem_v2_suite_breakdown.png`).

### 3. Pure-CPU Verification & Bug Fixes (`run_cpu_ablations.py`, `tests/test_crlem_cpu.py`)
- **Fixed Broken Import in `run_cpu_ablations.py`:** Updated stale `closed_form_e8_3probe` import to `exact_e8_topP_np` from `test_e8_math.py`.
- **Added Deterministic `pytest` Suite (`tests/test_crlem_cpu.py`):** 8/8 passing CPU tests verifying exact top-6 $E_8$ vs $3^8$ brute-force (`4.44e-16`), Hadamard-Root Resonance (`alpha* = 3/sqrt(2)`, `0.00%` root collapse at `alpha=2.45`), FWHT involution (`9.99e-16`), SplitMix64 uint64/int64 bit-exact parity (`10,000/10,000`), append-only CSR versioning (`0.0%` stale leakage across 2,000 ops), strict zero-lexical-overlap across all 48 `paraphrase_niah` pairs under Okapi BM25 tokenization, plotter smoke rendering, and byte-for-byte notebook parity.

### 4. Publication Preprint Template (`crlem_v2_preprint.tex`)
- Expanded into a full publication-grade SSRN / Preprints.org / Figshare LaTeX manuscript with 24 verified scholarly citations, complete mathematical derivations (Hadamard-Root Resonance Theorem, Exact Top-$P$ $E_8$ Decoding), TikZ architecture diagram, verified CPU tables, and explicit `[INSERT_T4_RESULTS]` tables ready for instant population upon receipt ingestion.

---

## Verified Single-T4 Benchmark Matrix (`crlem_t4_results.json`)

> *All GPU metrics below will be populated verbatim from the SHA-256 verified Colab T4 receipt before tagging `v0.4.0`.*

| Engine (`Qwen/Qwen2.5-0.5B-Instruct`, T4 FP16) | Scale | Index Size (Device) | Recall@8 (%) | E2E EM (%) | Peak VRAM (GiB) | p50 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Base Native FP16 KV-Cache | `[INSERT_T4_RESULTS]` | — (GPU) | OOM | OOM | `[INSERT_T4_RESULTS]` | — |
| **CRLEM-v2 (Exact 3P-$E_8$, $\alpha=2.45$)** | 128K | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` |
| **CRLEM-v2 (Exact 3P-$E_8$, $\alpha=2.45$)** | 1M | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` |
| **CRLEM-v2 (Exact 3P-$E_8$, $\alpha=2.45$)** | 10M | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` |
| FAISS IVF-SQ8 (76 B/slot, byte-matched) | 1M / 10M | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` |
| FAISS IVF-PQ (28 B/slot, low-byte) | 1M / 10M | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` |
| FAISS FlatIP Ceiling (260 B/slot, FP32) | 1M / 10M | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` |
| Okapi BM25 Lexical (zero digit drop) | 1M / 10M | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` |
| Dense-RAG (`BAAI/bge-small-en-v1.5`) | 1M / 10M | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` |
| Ablation: 3P-$E_8$ ($\alpha=2.0$) | 1M / 10M | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` |
| Ablation: Exact 3P-$\mathbb{Z}^8$ ($\alpha=2.45$) | 1M / 10M | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` |
| Ablation: 1P-$E_8$ / SimHash | 1M / 10M | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` | `[INSERT_T4_RESULTS]` |

### Key Suite-Level Takeaways (Live T4)
- **Zero-Lexical-Overlap `paraphrase_niah`:** `[INSERT_T4_RESULTS]`
- **Dual-Protocol `key_overwrite` (`autonomous` vs. `tombstoned`):** `[INSERT_T4_RESULTS]`
- **Live $\alpha=2.45$ vs. $\alpha=2.0$ Trade-Off on Real `Qwen2.5` Layer-15 States:** `[INSERT_T4_RESULTS]`

---

## Pure-CPU Verification Summary (Passed Before Release)

- `python3 test_e8_math.py`: **6/6 PASS** (`max d2 err = 4.44e-16`, `alpha=2.45` root collapse = `0.00%`, FWHT involution = `9.99e-16`, SplitMix64 parity = `10,000/10,000`, CSR versioning = `0.0%` stale leak across 2,000 ops & `872/872` historical snapshot reads, exact VRAM accounting verified).
- `pytest -v tests/test_crlem_cpu.py`: **8/8 PASS** (including all 48 `paraphrase_niah` zero-overlap checks, `run_cpu_ablations.py` quantizer tests, dual-chart plotter smoke test, and byte-for-byte notebook parity).

---

## Pre-Tag Release Checklist (Finalizing `v0.4.0`)

- [x] Audit `l4rp7/crlem-v2` and fix broken imports, T4 KV-cache OOM sweep hang, and Drive auto-export.
- [x] Pass 6/6 `test_e8_math.py` + 8/8 `pytest` pure-CPU checks.
- [x] Pre-build `v0.4.0` release notes and publication-grade SSRN / Preprints.org / Figshare LaTeX manuscript template.
- [ ] Run `CRLEM_v2_T4_Benchmark.ipynb` on Colab T4 (`Runtime -> Run all`) and ingest verified `crlem_t4_results.json`.
- [ ] Replace all `[INSERT_T4_RESULTS]` slots in `README.md`, `RELEASE_NOTES_v0.4.0.md`, and `crlem_v2_preprint.tex`; embed real `crlem_v2_hero.png` and `crlem_v2_suite_breakdown.png`.
- [ ] Bump `pyproject.toml`, `crlem_v2/__init__.py`, and `CITATION.cff` to `0.4.0`, cut GitHub release `v0.4.0`, and activate Zenodo DOI archival + SSRN / Preprints.org / Figshare upload.
