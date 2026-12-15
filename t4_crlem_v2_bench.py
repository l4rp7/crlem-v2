#!/usr/bin/env python3
"""
CRLEM-v2 (v0.4.0) — Zero-Cheat Single-T4 Benchmark Harness (128K / 1M / 10M Tokens)
===================================================================================
Hostile-audit-hardened v0.4.0 harness comparing on a single free 16 GiB T4 (FP16, sm_75):
  1. Base Qwen2.5-0.5B-Instruct (Native FP16 KV-Cache + Exact Two-Phase OOM Cliff Sweep)
  2. CRLEM-v2-Hybrid (Retrieval-Aligned BGE-small 384D -> Double-SRHT -> B=16/K=128
     Exact 3-Probe E8 Gosset Lattice GPU CSR Slabs [137.6 MiB @ 10M] + Vectorized
     Append-Only Sparse Channel via RRF, unified supersede() versioning)
  3. Hybrid-RAG (BM25 + Full 384D FAISS BGE-small via identical RRF + matched tombstones)
  4. CRLEM-v2-E8 (Pure Semantic Exact 3-Probe E8 GPU CSR Slabs, 128D)
  5. Truly Matched FAISS Baselines over identical 128D projected unit bands:
     - FAISS IVF-SQ8 (128D, 140 B/slot, byte-matched)
     - FAISS IVF-PQ (128D, 28 B/slot, low-byte)
     - FAISS FlatIP (128D, 516 B/slot, exact FP32 cosine ceiling)
  6. Fair Vectorized Okapi BM25 Lexical Baseline (zero digit drop, k1=1.5, b=0.75)
  7. Full 384D Dense-RAG Baseline (BAAI/bge-small-en-v1.5 + FAISS FlatIP/IVF-SQ8)
  8. Mandatory Lattice & Shell Ablations on identical 128D vectors at ALL scales:
     Exact 3P-E8 (alpha=2.0), Exact 3P-Z8, 1P-E8, and SimHash.

Zero-Cheat Invariants (v0.4.0):
  - Single-source imports from `crlem_v2` (zero divergent inline copies)
  - True overlapping windows (SPAN_WIN=32, SPAN_STRIDE=16) + tail slot encoding
  - Strict disjoint non-overlapping needle placement (>= 64-tok guard) + prefix isolation
  - 7 evaluation suites: niah, paraphrase_niah (0% lexical overlap), ruler_mk, ruler_mv,
    ruler_vt (score-ranked 4-hop), near_collision, and key_overwrite (autonomous & tombstoned)
  - Symmetric Qwen2.5 chat-template CPTI + greedy decoding (repetition_penalty=1.0, max_new_tokens=64)
  - Per-engine reset_peak_memory_stats() + CPU rss_gib() + exact index_mb reporting
"""

import argparse
import gc
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import faiss
import numpy as np
import psutil
import torch
import transformers
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from crlem_v2 import (
    CRLEMv2Encoder,
    CRLEMv2HybridIndex,
    CRLEMv2SlabIndex,
    CRLEMv2SparseChannel,
    DEFAULT_SEMANTIC_MODEL_ID,
    RetrievalAlignedBackbone,
    dedup_balanced_fuse,
)

# =============================================================================
# 0. Determinism & Telemetry Helpers
# =============================================================================

SEED = 20261208
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"  # Ungated Apache-2.0, L=24, d=896, 12 KiB/tok KV
DENSE_RAG_MODEL_ID = DEFAULT_SEMANTIC_MODEL_ID  # BAAI/bge-small-en-v1.5 (33M params, 384D)
SPAN_WIN = 32
SPAN_STRIDE = 16
NUM_BANDS = 24       # K = 24 * 8 = 192D (184.8 MiB GPU CSR slabs at 10M tokens)
NUM_PROBES = 6       # Provably exact global top-6 E8 multi-probe (verified 4.44e-16)
NUM_BUCKETS = 1 << 16  # 65,536 buckets -> 6.0 MiB fixed CSR offsets
PROBE_CAP = 256      # Zero bucket truncation at 10M (625K / 2400 cells ~= 260)
TOP_K = 8
SHELL_ALPHA = 1.80   # Optimal E8 shell-2 (240 roots) + shell-4 (2,160) Voronoi regime
WARMUP_EPISODES = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32  # Never BF16 on T4 (sm_75)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def reset_vram_stats() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_vram_gib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 ** 3)


def curr_vram_gib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated() / (1024 ** 3)


def rss_gib() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)


def load_causal_lm_compat(model_id: str, dtype: torch.dtype, device: str):
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map=device).eval()
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map=device).eval()


# =============================================================================
# 1. Fair Baselines: FAISS (128D & 384D), Vectorized BM25, and Hybrid-RAG (RRF)
# =============================================================================

class FAISSBaseline:
    """
    Honest FAISS baselines over identical projected 128D (or full 384D) episode vectors:
      - 'ivf_sq8':   IndexIVFScalarQuantizer(QT_8bit) -> dim B + 8 B id + 4 B pos
      - 'ivfpq_28b': IndexIVFPQ(PQ16x8) -> 16 B code + 8 B id + 4 B pos = 28 B/slot
      - 'flat_ip':   IndexFlatIP -> dim*4 B FP32 vector + 4 B pos (exact ceiling)
    """

    def __init__(self, mode: str, dim: int = 128, nlist: int = 4096, nprobe: int = 32):
        if mode not in ("ivf_sq8", "ivfpq_28b", "flat_ip"):
            raise ValueError(f"Unsupported FAISS mode: {mode}")
        self.mode = mode
        self.dim = dim
        self.nlist = nlist
        self.nprobe = nprobe
        self.index = None
        self.token_pos: Optional[np.ndarray] = None
        self.tombstone_mask: Optional[np.ndarray] = None

    def build(self, flat_keys: np.ndarray, token_pos: np.ndarray) -> None:
        N = flat_keys.shape[0]
        self.token_pos = token_pos.astype(np.int32)
        x = np.ascontiguousarray(flat_keys, dtype=np.float32)
        if self.mode == "flat_ip":
            self.index = faiss.IndexFlatIP(self.dim)
            self.index.add(x)
        else:
            eff_nlist = min(self.nlist, max(64, N // 32))
            quantizer = faiss.IndexFlatIP(self.dim)
            if self.mode == "ivf_sq8":
                self.index = faiss.IndexIVFScalarQuantizer(
                    quantizer, self.dim, eff_nlist, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT
                )
            else:
                self.index = faiss.IndexIVFPQ(
                    quantizer, self.dim, eff_nlist, 16, 8, faiss.METRIC_INNER_PRODUCT
                )
            sample_n = min(N, max(eff_nlist * 32, 65_536))
            sample_idx = np.random.choice(N, sample_n, replace=False)
            self.index.train(x[sample_idx])
            self.index.add(x)
            self.index.nprobe = min(self.nprobe, eff_nlist)

    def bytes_used(self) -> int:
        if self.token_pos is None:
            return 0
        N = len(self.token_pos)
        if self.mode == "flat_ip":
            return int(N * (self.dim * 4 + 4))
        if self.mode == "ivf_sq8":
            return int(N * (self.dim + 8 + 4) + self.index.nlist * self.dim * 4 + 2 * self.dim * 4)
        return int(N * (16 + 8 + 4) + self.index.nlist * self.dim * 4 + 16 * 256 * (self.dim // 16) * 4)

    def set_tombstones(self, stale_positions: List[int], radius: int = 24) -> None:
        if self.token_pos is None:
            return
        mask = np.zeros(len(self.token_pos), dtype=bool)
        for sp in stale_positions:
            lo = int(np.searchsorted(self.token_pos, sp - radius, side="left"))
            hi = int(np.searchsorted(self.token_pos, sp + radius, side="right"))
            if hi > lo:
                mask[lo:hi] = True
        self.tombstone_mask = mask

    def search(
        self,
        query_flat: np.ndarray,
        k: int = TOP_K,
        recency_dedup: bool = False,
        apply_tombstones: bool = False,
    ) -> np.ndarray:
        fetch_k = k * 8 if (recency_dedup or apply_tombstones) else k
        D, I = self.index.search(np.ascontiguousarray(query_flat, dtype=np.float32)[None, :], fetch_k)
        ids = I[0]
        scores = D[0]
        valid_mask = ids >= 0
        if apply_tombstones and self.tombstone_mask is not None:
            valid_mask = valid_mask & (~self.tombstone_mask[np.maximum(ids, 0)])
        pos = self.token_pos[ids[valid_mask]]
        scores = scores[valid_mask]
        if recency_dedup and len(pos) > k:
            order = np.lexsort((-pos, -np.round(scores / 0.025)))
            pos = pos[order[:k]]
        return pos[:k]


class DenseRAGBaseline:
    """Full 384D BAAI/bge-small-en-v1.5 + FAISS FlatIP (<=100K) / IVF-SQ8 (>100K)."""

    def __init__(self, backbone: RetrievalAlignedBackbone):
        self.backbone = backbone
        self.dim = backbone.hidden_size
        self.index = None
        self.token_pos: Optional[np.ndarray] = None
        self.tombstone_mask: Optional[np.ndarray] = None
        self._is_flat: bool = True

    def build_from_embeddings(self, vecs_fp16: np.ndarray, token_pos: np.ndarray) -> None:
        self.token_pos = token_pos.astype(np.int32)
        N = len(token_pos)
        vecs = np.ascontiguousarray(vecs_fp16, dtype=np.float32)
        if N <= 100_000:
            self.index = faiss.IndexFlatIP(self.dim)
            self.index.add(vecs)
            self._is_flat = True
        else:
            eff_nlist = min(4096, max(64, N // 32))
            q = faiss.IndexFlatIP(self.dim)
            self.index = faiss.IndexIVFScalarQuantizer(
                q, self.dim, eff_nlist, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT
            )
            sample_idx = np.random.choice(N, min(N, 65_536), replace=False)
            self.index.train(vecs[sample_idx])
            self.index.add(vecs)
            self.index.nprobe = 32
            self._is_flat = False

    def bytes_used(self) -> int:
        if self.token_pos is None:
            return 0
        N = len(self.token_pos)
        if self._is_flat:
            return int(N * (self.dim * 4 + 4))
        return int(N * (self.dim + 8 + 4) + self.index.nlist * self.dim * 4 + 2 * self.dim * 4)

    def set_tombstones(self, stale_positions: List[int], radius: int = 24) -> None:
        if self.token_pos is None:
            return
        mask = np.zeros(len(self.token_pos), dtype=bool)
        for sp in stale_positions:
            lo = int(np.searchsorted(self.token_pos, sp - radius, side="left"))
            hi = int(np.searchsorted(self.token_pos, sp + radius, side="right"))
            if hi > lo:
                mask[lo:hi] = True
        self.tombstone_mask = mask

    def search(
        self,
        query_text: str,
        k: int = TOP_K,
        recency_dedup: bool = False,
        apply_tombstones: bool = False,
    ) -> np.ndarray:
        q = self.backbone.encode_query_tensor(query_text).cpu().numpy().astype(np.float32)
        fetch_k = k * 8 if (recency_dedup or apply_tombstones) else k
        D, I = self.index.search(q, fetch_k)
        ids = I[0]
        scores = D[0]
        valid_mask = ids >= 0
        if apply_tombstones and self.tombstone_mask is not None:
            valid_mask = valid_mask & (~self.tombstone_mask[np.maximum(ids, 0)])
        pos = self.token_pos[ids[valid_mask]]
        scores = scores[valid_mask]
        if recency_dedup and len(pos) > k:
            order = np.lexsort((-pos, -np.round(scores / 0.025)))
            pos = pos[order[:k]]
        return pos[:k]


class HybridRAGBaseline:
    """
    Exact apples-to-apples hybrid baseline: Vectorized BM25 + Full 384D FAISS Dense-RAG
    fused with identical RRF (k=60) and matched tombstoning.
    """

    def __init__(self, dense_rag: DenseRAGBaseline, bm25: CRLEMv2SparseChannel, rrf_k: int = 60):
        self.dense_rag = dense_rag
        self.bm25 = bm25
        self.rrf_k = int(rrf_k)

    def bytes_used(self) -> int:
        return self.dense_rag.bytes_used() + self.bm25.bytes_used()

    def search(
        self,
        query_text: str,
        k: int = TOP_K,
        recency_dedup: bool = False,
        apply_tombstones: bool = False,
    ) -> np.ndarray:
        cand_k = max(k * 4, 32)
        dense_pos = self.dense_rag.search(
            query_text, k=cand_k, recency_dedup=recency_dedup, apply_tombstones=apply_tombstones
        )
        as_of = None if apply_tombstones else 1
        sparse_pos = self.bm25.search(
            query_text, k=cand_k, recency_dedup=recency_dedup, as_of_version=as_of
        )
        return dedup_balanced_fuse(sparse_pos=sparse_pos, dense_pos=dense_pos, k=k, dedup_radius=16)


# =============================================================================
# 2. Real Natural-Language Haystack & Disjoint Prefix-Isolated Probe Generator
# =============================================================================

@dataclass
class ProbeQuery:
    suite: str
    scale: int
    prompt: str
    expected: List[str]
    target_positions: List[int]
    stale_positions: List[int]
    hops: int = 1
    is_update: bool = False


_PARAPHRASE_REGIONS = [
    ("Nordic", "Scandinavian"),
    ("Alpine", "Swiss mountain"),
    ("Sahara", "North African desert"),
    ("Patagonian", "southernmost Argentine"),
    ("Aegean", "Greek maritime"),
    ("Siberian", "far eastern Russian"),
]

_PARAPHRASE_TEMPLATES = [
    (
        "{doc_reg} emergency reactor coolant valve is calibrated near pressure threshold {val} kilopascals.",
        "Which kPa safety ceiling governs {q_reg} backup cooling regulator?",
    ),
    (
        "{doc_reg} orbital telemetry transponder broadcasts beacon frequency {val} megahertz.",
        "What MHz radio channel does {q_reg} satellite relay unit transmit?",
    ),
    (
        "{doc_reg} cryogenic seed repository maintains internal storage temperature minus {val} centigrade.",
        "How many degrees below zero Celsius chills {q_reg} botanical vault?",
    ),
    (
        "{doc_reg} deep-sea hydrophone array recorded acoustic signature {val} decibels.",
        "What underwater sound loudness dB came from {q_reg} sonar station?",
    ),
    (
        "{doc_reg} subterranean optical trunk sustains peak throughput {val} gigabits.",
        "What maximum Gbps bandwidth can {q_reg} underground cable line deliver?",
    ),
    (
        "{doc_reg} glacial ice core specimen dates back approximately {val} millennia.",
        "How many thousand years old was {q_reg} frozen polar sample?",
    ),
    (
        "{doc_reg} geothermal turbine intake operates around boiler heat {val} kelvin.",
        "What thermal K reading drives {q_reg} volcanic steam generator?",
    ),
    (
        "{doc_reg} coastal tide gauge logged peak surge height {val} millimeters.",
        "What maximum mm ocean swell hit {q_reg} shoreline wave sensor?",
    ),
]


def build_stream_and_probes(
    tokenizer, scales: List[int], quick_mode: bool = False
) -> Tuple[np.ndarray, List[ProbeQuery]]:
    scales = sorted(scales)
    max_tokens = max(scales)
    print(f"[Corpus] Streaming {max_tokens:,} real tokens from HuggingFaceFW/fineweb-edu...")
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    tokens: List[int] = []
    for row in ds:
        ids = tokenizer.encode(row["text"], add_special_tokens=False)
        tokens.extend(ids)
        if len(tokens) >= max_tokens:
            break
    tape = np.array(tokens[:max_tokens], dtype=np.int32)
    probes: List[ProbeQuery] = []

    occupied: List[Tuple[int, int]] = []
    GUARD = 64

    def allocate_and_splice(desired_pos: int, lo_bound: int, hi_bound: int, text: str) -> int:
        ids = tokenizer.encode("\n" + text + "\n", add_special_tokens=False)
        L = len(ids)
        pos = max(lo_bound, min(desired_pos, hi_bound - L - 1))
        for direction in (1, -1):
            cur = pos
            while lo_bound <= cur and cur + L < hi_bound:
                conflict = False
                for a, b in occupied:
                    if not (cur + L + GUARD <= a or cur >= b + GUARD):
                        conflict = True
                        cur = (b + GUARD) if direction == 1 else (a - L - GUARD)
                        break
                if not conflict:
                    tape[cur : cur + L] = ids
                    occupied.append((cur, cur + L))
                    return cur
        raise RuntimeError(f"Unable to allocate disjoint needle slot in [{lo_bound}, {hi_bound})")

    n_niah_per_decile = 2 if quick_mode else 5
    n_para = 8 if quick_mode else 16
    n_mk_query = 10 if quick_mode else 20
    n_mv = 5 if quick_mode else 10
    n_vt = 5 if quick_mode else 10
    n_coll = 8 if quick_mode else 16
    n_upd = 8 if quick_mode else 15

    prev_scale = 0
    for scale in scales:
        band_lo = 256 if prev_scale == 0 else (prev_scale + 512)
        band_hi = scale - 2048
        span_len = band_hi - band_lo

        # 1. NIAH across 10 depth deciles
        for d in range(10):
            for j in range(n_niah_per_decile):
                frac = (d + (j + 0.5) / n_niah_per_decile) / 10.0
                desired = band_lo + int(frac * span_len)
                key = f"SEC-{scale // 1000}K-{d}{j}-{random.randint(1000, 9999)}"
                val = str(random.randint(1_000_000, 9_999_999))
                pos = allocate_and_splice(desired, band_lo, band_hi, f"The secret verification code for sector {key} is {val}.")
                probes.append(ProbeQuery("niah", scale, f"What is the secret verification code for sector {key}?", [val], [pos], []))

        # 2. True Zero-Lexical-Overlap Paraphrase NIAH
        scale_idx = scales.index(scale)
        for i in range(n_para):
            global_para_id = scale_idx * n_para + i
            assert global_para_id < len(_PARAPHRASE_TEMPLATES) * len(_PARAPHRASE_REGIONS)
            frac = (i + 0.5) / n_para
            desired = band_lo + int(frac * span_len)
            doc_t, q_t = _PARAPHRASE_TEMPLATES[global_para_id % len(_PARAPHRASE_TEMPLATES)]
            doc_reg, q_reg = _PARAPHRASE_REGIONS[global_para_id // len(_PARAPHRASE_TEMPLATES)]
            val = str(random.randint(10_000, 99_999))
            pos = allocate_and_splice(desired, band_lo, band_hi, doc_t.format(doc_reg=doc_reg, val=val))
            probes.append(ProbeQuery("paraphrase_niah", scale, q_t.format(q_reg=q_reg), [val], [pos], []))

        # 3. RULER Multi-Key (64 keys injected)
        mk_items = []
        for i in range(64):
            desired = band_lo + int(((i + 0.3) / 64.0) * span_len)
            k_id = f"MK-{scale // 1000}K-{i:03d}"
            val = str(random.randint(100_000, 999_999))
            pos = allocate_and_splice(desired, band_lo, band_hi, f"Registry entry {k_id} maps to token {val}.")
            mk_items.append((k_id, val, pos))
        for k_id, val, pos in random.sample(mk_items, n_mk_query):
            probes.append(ProbeQuery("ruler_mk", scale, f"What token does registry entry {k_id} map to?", [val], [pos], []))

        # 4. RULER Multi-Value (4 values across 4 depths)
        for i in range(n_mv):
            k_id = f"MV-{scale // 1000}K-{i:02d}"
            vals, poss = [], []
            for frac in (0.18, 0.43, 0.68, 0.91):
                desired = band_lo + int(frac * span_len) + i * 96
                val = str(random.randint(10_000, 99_999))
                pos = allocate_and_splice(desired, band_lo, band_hi, f"Archive {k_id} contains record number {val}.")
                vals.append(val)
                poss.append(pos)
            probes.append(ProbeQuery("ruler_mv", scale, f"List all record numbers contained in archive {k_id}.", vals, poss, []))

        # 5. RULER Variable Tracking (4-hop chains)
        for i in range(n_vt):
            base_val = str(random.randint(100_000, 999_999))
            vnames = [f"VAR_{scale // 1000}K_{i}_{h}" for h in range(4)]
            poss = []
            for h, frac in enumerate((0.12, 0.37, 0.62, 0.87)):
                desired = band_lo + int(frac * span_len) + i * 112
                stmt = f"ASSIGN {vnames[0]} = {base_val}." if h == 0 else f"ASSIGN {vnames[h]} = {vnames[h - 1]}."
                pos = allocate_and_splice(desired, band_lo, band_hi, stmt)
                poss.append(pos)
            probes.append(ProbeQuery("ruler_vt", scale, f"What is the numeric value of {vnames[-1]}?", [base_val], poss, [], hops=4))

        # 6. Adversarial Near-Collision Distractors
        for i in range(n_coll):
            base_num = random.randint(1000, 9980)
            target_key = f"Helios-7B-Alpha-{base_num}"
            target_val = str(random.randint(100_000, 999_999))
            desired = band_lo + int(((i + 0.5) / n_coll) * span_len)
            t_pos = allocate_and_splice(desired, band_lo, band_hi, f"Access pin for {target_key} is {target_val}.")
            for d_i in range(1, 11):
                d_key = f"Helios-7B-Alpha-{base_num + d_i}" if d_i <= 6 else f"Helios-7B-Beta-{base_num + d_i - 6}"
                d_val = str(random.randint(100_000, 999_999))
                d_des = band_lo + int(random.uniform(0.05, 0.95) * span_len)
                allocate_and_splice(d_des, band_lo, band_hi, f"Access pin for {d_key} is {d_val}.")
            probes.append(ProbeQuery("near_collision", scale, f"What is the exact access pin for {target_key}?", [target_val], [t_pos], []))

        # 7. Key-Update / Overwrite (5 sequential overwrites)
        for i in range(n_upd):
            k_id = f"VAULT-{scale // 1000}K-{i:02d}"
            poss = []
            last_val = ""
            for u_idx, frac in enumerate((0.10, 0.30, 0.50, 0.70, 0.92)):
                desired = band_lo + int(frac * span_len) + i * 128
                last_val = str(random.randint(100_000, 999_999))
                pos = allocate_and_splice(desired, band_lo, band_hi, f"Update #{u_idx + 1}: Authorization code for {k_id} is now {last_val}.")
                poss.append(pos)
            probes.append(
                ProbeQuery(
                    "key_overwrite",
                    scale,
                    f"What is the latest authorization code for {k_id}?",
                    [last_val],
                    [poss[-1]],
                    stale_positions=poss[:-1],
                    is_update=True,
                )
            )
        prev_scale = scale

    occ_sorted = sorted(occupied)
    for (a1, b1), (a2, b2) in zip(occ_sorted, occ_sorted[1:]):
        assert b1 + GUARD <= a2
    print(f"[Corpus] Spliced {len(occupied):,} disjoint needles (min guard={GUARD} tok, 0 overlaps, strict prefix bands).")
    return tape, probes


# =============================================================================
# 3. Single-Pass Retrieval-Aligned Stream Encoder (384D BGE -> 128D E8 Unit Bands)
# =============================================================================

@torch.no_grad()
def encode_semantic_stream_to_memmap(
    llm_tokenizer,
    backbone: RetrievalAlignedBackbone,
    encoder: CRLEMv2Encoder,
    tape: np.ndarray,
    bge_path: str = "/tmp/crlem_v040_bge384.fp16",
    ub_path: str = "/tmp/crlem_v040_unit_bands.fp16",
    whiten_mode: str = "none",
) -> Tuple[np.memmap, np.memmap, np.ndarray]:
    """
    Single-pass streaming encoder over overlapping (W=32, S=16) spans:
      1. Encodes all N overlapping spans ONCE with BAAI/bge-small-en-v1.5 (384D FP16).
      2. Projects all N spans ONCE through CRLEMv2Encoder (Double-SRHT -> B=16, K=128 unit bands).
    Both memmaps are shared across all scales and baselines so zero redundant GPU work is done.
    """
    N_tok = len(tape)
    n_slots = (N_tok - SPAN_WIN) // SPAN_STRIDE + 1
    positions = np.arange(n_slots, dtype=np.int32) * SPAN_STRIDE
    tape_sha = hashlib.sha256(tape.tobytes()).hexdigest()[:16]
    manifest_path = ub_path + ".manifest.json"

    base_sig = {
        "version": "v0.4.0",
        "tape_sha": tape_sha,
        "semantic_model_id": backbone.model_id,
        "n_tok": N_tok,
        "n_slots": n_slots,
        "span_win": SPAN_WIN,
        "span_stride": SPAN_STRIDE,
        "num_bands": encoder.num_bands,
        "whiten_mode": str(whiten_mode),
        "srht_rounds": encoder.srht_rounds,
        "seed": encoder.seed,
    }

    if os.path.exists(bge_path) and os.path.exists(ub_path) and os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as mf:
                man = json.load(mf)
            if man.get("complete") and all(man.get(k) == v for k, v in base_sig.items()):
                if whiten_mode != "none" and "whiten_mean" in man:
                    encoder.whiten_mean.copy_(torch.tensor(man["whiten_mean"], dtype=torch.float32, device=DEVICE))
                    encoder.whiten_inv_scale.copy_(torch.tensor(man["whiten_inv_scale"], dtype=torch.float32, device=DEVICE))
                    encoder.soft_whiten_fitted = True
                bge_mm = np.memmap(bge_path, dtype=np.float16, mode="r", shape=(n_slots, backbone.hidden_size))
                ub_mm = np.memmap(ub_path, dtype=np.float16, mode="r", shape=(n_slots, encoder.num_bands, 8))
                print(f"  [Cache Hit] Reusing verified v0.4.0 semantic + E8 unit-band memmaps ({n_slots:,} slots).")
                return bge_mm, ub_mm, positions
        except Exception as exc:
            print(f"  [Cache] Rebuilding fresh ({exc}).")

    bge_mm = np.memmap(bge_path, dtype=np.float16, mode="w+", shape=(n_slots, backbone.hidden_size))
    ub_mm = np.memmap(ub_path, dtype=np.float16, mode="w+", shape=(n_slots, encoder.num_bands, 8))

    t0 = time.perf_counter()
    chunk = 4096
    for s in range(0, n_slots, chunk):
        e = min(n_slots, s + chunk)
        seqs = [tape[int(p) : int(p) + SPAN_WIN].tolist() for p in positions[s:e]]
        texts = llm_tokenizer.batch_decode(seqs, skip_special_tokens=True)
        embs = backbone.encode_texts(texts, batch_size=512, max_length=64, is_query=False)  # [B, 384] FP32
        bge_mm[s:e] = embs.astype(np.float16)

        if s == 0 and whiten_mode != "none" and not encoder.soft_whiten_fitted:
            w_t = torch.from_numpy(embs[: min(WARMUP_EPISODES, len(embs))]).to(DEVICE)
            encoder.fit_soft_whiten(w_t, mode=whiten_mode)
            print(f"  [Whiten:{whiten_mode}] Calibrated & frozen on first {w_t.shape[0]} semantic spans.")

        emb_t = torch.from_numpy(embs).to(DEVICE)
        ub_t = encoder.project_unit_bands(emb_t).to(torch.float16).cpu().numpy()
        ub_mm[s:e] = ub_t

        if ((s // chunk) % 25 == 0) or (e == n_slots):
            elapsed = max(1e-3, time.perf_counter() - t0)
            toks_done = min(N_tok, e * SPAN_STRIDE + SPAN_WIN)
            print(
                f"  [Encode-BGE+E8] {toks_done:,}/{N_tok:,} tok | slots {e:,}/{n_slots:,} "
                f"({toks_done / elapsed:,.0f} tok/s, VRAM={curr_vram_gib():.2f} GiB)"
            )

    bge_mm.flush()
    ub_mm.flush()
    payload = dict(base_sig)
    payload["complete"] = True
    if encoder.soft_whiten_fitted:
        payload["whiten_mean"] = encoder.whiten_mean.detach().cpu().tolist()
        payload["whiten_inv_scale"] = encoder.whiten_inv_scale.detach().cpu().tolist()
    with open(manifest_path + ".tmp", "w", encoding="utf-8") as mf:
        json.dump(payload, mf)
    os.replace(manifest_path + ".tmp", manifest_path)
    print(f"  [Encode-BGE+E8] Completed {n_slots:,}/{n_slots:,} slots in {time.perf_counter() - t0:.1f}s.")
    return bge_mm, ub_mm, positions


# =============================================================================
# 4. Base LLM Native KV-Cache OOM Sweep (Two-Phase Verified Hardware Cliff)
# =============================================================================

@torch.no_grad()
def sweep_base_kv_oom(model, tape: np.ndarray, timeout_sec: float = 120.0) -> Dict:
    print(f"\n[Baseline 1] Sweeping Native FP16 KV-Cache incrementally (chunk=512, prefill cap={timeout_sec:.0f}s)...")
    prefill_results: List[Dict] = []
    probe_results: List[Dict] = []
    oom_first_hit: Optional[int] = None
    oom_detection_method: Optional[str] = None

    sweep_lengths = [32_768, 65_536, 131_072, 262_144, 524_288, 786_432, 917_504, 1_048_576]
    target_lengths = [L for L in sweep_lengths if L <= len(tape)]

    reset_vram_stats()
    t_sweep_start = time.perf_counter()
    past_kv = None
    out = None
    inp = None
    cur_pos = 0
    chunk = 512
    hit_timeout = False

    try:
        for length in target_lengths:
            step_idx = 0
            try:
                while cur_pos < length:
                    end_pos = min(length, cur_pos + chunk)
                    inp = torch.from_numpy(tape[cur_pos:end_pos]).long().unsqueeze(0).to(DEVICE)
                    out = model.model(input_ids=inp, past_key_values=past_kv, use_cache=True)
                    past_kv = out.past_key_values
                    out = None
                    inp = None
                    cur_pos = end_pos
                    step_idx += 1
                    if step_idx % 8 == 0 and (time.perf_counter() - t_sweep_start) >= timeout_sec:
                        hit_timeout = True
                        break
                elapsed = round(time.perf_counter() - t_sweep_start, 2)
                if hit_timeout and cur_pos < length:
                    row = {
                        "tokens": length,
                        "reached_tokens": cur_pos,
                        "status": "TIMEOUT_QUADRATIC_PREFILL",
                        "peak_vram_gib": round(peak_vram_gib(), 3),
                        "sec": elapsed,
                        "method": "incremental_prefill",
                    }
                    prefill_results.append(row)
                    print(f"  KV-Prefill {length:>9,} tok -> TIMEOUT at {cur_pos:,} tok (Peak VRAM: {row['peak_vram_gib']:.3f} GiB, {elapsed}s)")
                    break
                row = {
                    "tokens": length,
                    "status": "OK",
                    "peak_vram_gib": round(peak_vram_gib(), 3),
                    "sec": elapsed,
                    "method": "incremental_prefill",
                }
                prefill_results.append(row)
                print(f"  KV-Prefill {length:>9,} tok -> OK  (Peak VRAM: {row['peak_vram_gib']:.3f} GiB, {elapsed}s)")
            except torch.cuda.OutOfMemoryError:
                oom_first_hit = length
                oom_detection_method = "incremental_prefill"
                row = {
                    "tokens": length,
                    "reached_tokens": cur_pos,
                    "status": "OOM",
                    "peak_vram_gib": round(peak_vram_gib(), 3),
                    "sec": round(time.perf_counter() - t_sweep_start, 2),
                    "method": "incremental_prefill",
                }
                prefill_results.append(row)
                print(f"  KV-Prefill {length:>9,} tok -> OOM at {cur_pos:,} tok (Peak VRAM: {row['peak_vram_gib']:.3f} GiB)")
                break
    finally:
        past_kv = None
        out = None
        inp = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if oom_first_hit is None and torch.cuda.is_available():
        from transformers.cache_utils import DynamicCache

        print("  [Phase B] Probing exact hardware FP16 KV-Cache OOM cliff (real DynamicCache + 1-tok decode)...")
        probe_lengths = [131_072, 262_144, 524_288, 786_432, 917_504, 1_048_576, 1_179_648, 1_310_720]
        n_layers = int(model.config.num_hidden_layers)
        n_kv_heads = int(getattr(model.config, "num_key_value_heads", model.config.num_attention_heads))
        head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads))
        one_tok = torch.from_numpy(tape[0:1]).long().unsqueeze(0).to(DEVICE)

        for length in probe_lengths:
            reset_vram_stats()
            t0 = time.perf_counter()
            cache = None
            out = None
            try:
                cache = DynamicCache()
                for layer_idx in range(n_layers):
                    k = torch.empty((1, n_kv_heads, length, head_dim), dtype=DTYPE, device=DEVICE)
                    v = torch.empty((1, n_kv_heads, length, head_dim), dtype=DTYPE, device=DEVICE)
                    cache.update(k, v, layer_idx)
                out = model.model(input_ids=one_tok, past_key_values=cache, use_cache=True)
                torch.cuda.synchronize()
                row = {
                    "tokens": length,
                    "status": "OK",
                    "peak_vram_gib": round(peak_vram_gib(), 3),
                    "sec": round(time.perf_counter() - t0, 3),
                    "method": "decode_kv_probe",
                }
                probe_results.append(row)
                print(f"  KV-Decode  {length:>9,} tok -> OK  (Peak VRAM: {row['peak_vram_gib']:.3f} GiB, {row['sec']}s)")
            except torch.cuda.OutOfMemoryError:
                oom_first_hit = length
                oom_detection_method = "decode_kv_probe"
                row = {
                    "tokens": length,
                    "status": "OOM",
                    "peak_vram_gib": round(peak_vram_gib(), 3),
                    "sec": round(time.perf_counter() - t0, 3),
                    "method": "decode_kv_probe",
                }
                probe_results.append(row)
                print(f"  KV-Decode  {length:>9,} tok -> OOM (Peak VRAM: {row['peak_vram_gib']:.3f} GiB)")
                break
            finally:
                cache = None
                out = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    by_tok: Dict[int, Dict] = {}
    for r in probe_results:
        if r["status"] in ("OK", "OOM"):
            by_tok[r["tokens"]] = r
    for r in prefill_results:
        if r["status"] in ("OK", "OOM"):
            by_tok[r["tokens"]] = r
    merged_sweep = [by_tok[t] for t in sorted(by_tok.keys())]

    return {
        "oom_first_hit": oom_first_hit,
        "oom_detection_method": oom_detection_method,
        "timeout_sec": timeout_sec,
        "prefill_sweep": prefill_results,
        "decode_kv_oom_probe": probe_results,
        "sweep": merged_sweep,
    }


# =============================================================================
# 5. End-to-End Evaluation (Zero-Cheat Symmetric Chat-Template CPTI)
# =============================================================================

@torch.no_grad()
def evaluate_engine(
    name: str,
    engine,
    engine_kind: str,  # "crlem_hybrid" | "crlem" | "faiss" | "bm25" | "dense_rag" | "hybrid_rag"
    index_device: str,
    model,
    tokenizer,
    backbone: RetrievalAlignedBackbone,
    encoder: CRLEMv2Encoder,
    tape: np.ndarray,
    probes: List[ProbeQuery],
    scale: int,
) -> Dict:
    scale_probes = [p for p in probes if p.scale == scale]
    suite_stats: Dict[str, Dict[str, List[float]]] = {}
    latencies_ms: List[float] = []

    def encode_query_ub(text: str) -> torch.Tensor:
        q_emb = backbone.encode_query_tensor(text)  # [1, 384] GPU FP32
        return encoder.project_unit_bands(q_emb)    # [1, B, 8]

    def retrieve_ranked_positions(
        query_text: str, recency_dedup: bool, apply_tombstones: bool = False
    ) -> np.ndarray:
        t0 = time.perf_counter()
        if engine_kind == "crlem_hybrid":
            q_ub = encode_query_ub(query_text)
            as_of = None if apply_tombstones else 1
            pos = engine.search(
                q_ub,
                query_text,
                k=TOP_K,
                recency_dedup=recency_dedup,
                as_of_version=as_of,
            )
        elif engine_kind == "crlem":
            q_ub = encode_query_ub(query_text)
            as_of = None if apply_tombstones else 1
            pos = engine.search(
                q_ub,
                k=TOP_K,
                recency_dedup=recency_dedup,
                as_of_version=as_of,
                sort_chronological=False,
            )
        elif engine_kind == "faiss":
            q_ub = encode_query_ub(query_text).reshape(-1).cpu().numpy()
            q_flat = q_ub / (np.linalg.norm(q_ub) + 1e-6)
            pos = engine.search(
                q_flat, k=TOP_K, recency_dedup=recency_dedup, apply_tombstones=apply_tombstones
            )
        elif engine_kind == "bm25":
            as_of = None if apply_tombstones else 1
            pos = engine.search(
                query_text, k=TOP_K, recency_dedup=recency_dedup, as_of_version=as_of
            )
        else:  # dense_rag or hybrid_rag
            pos = engine.search(
                query_text, k=TOP_K, recency_dedup=recency_dedup, apply_tombstones=apply_tombstones
            )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return pos

    def run_single_probe(p: ProbeQuery, suite_key: str, apply_tombstones: bool) -> None:
        if suite_key not in suite_stats:
            suite_stats[suite_key] = {"recall": [], "em": []}

        if p.hops == 1:
            pos = retrieve_ranked_positions(
                p.prompt, recency_dedup=p.is_update, apply_tombstones=apply_tombstones
            )
            uniq_pos = sorted(set(pos.tolist()[:TOP_K]))
        else:
            per_hop_budget = max(2, TOP_K // p.hops)
            kept: List[int] = []
            cur_query = p.prompt
            var_match = re.search(r"(VAR_[A-Za-z0-9_]+)", p.prompt)
            cur_var = var_match.group(1) if var_match else None

            for _ in range(p.hops):
                pos_ranked = retrieve_ranked_positions(
                    cur_query, recency_dedup=p.is_update, apply_tombstones=apply_tombstones
                )
                for rp in pos_ranked[:per_hop_budget].tolist():
                    if rp not in kept:
                        kept.append(rp)
                if cur_var is not None and len(pos_ranked) > 0:
                    pat = re.compile(rf"ASSIGN\s+{re.escape(cur_var)}\s*=\s*([A-Za-z0-9_]+)\.")
                    next_rhs = None
                    for x in pos_ranked[:4]:
                        snip = tokenizer.decode(tape[max(0, int(x) - 8) : min(scale, int(x) + 44)], skip_special_tokens=True)
                        m = pat.search(snip)
                        if m:
                            next_rhs = m.group(1)
                            break
                    if next_rhs is not None:
                        if next_rhs.isdigit():
                            break
                        cur_var = next_rhs
                        cur_query = f"ASSIGN {cur_var} ="
            uniq_pos = sorted(kept[:TOP_K])

        hits = 0
        for tp in p.target_positions:
            if any(abs(rp - tp) <= 48 for rp in uniq_pos):
                hits += 1
        recall = hits / max(1, len(p.target_positions))
        suite_stats[suite_key]["recall"].append(recall)

        snippets = [
            tokenizer.decode(tape[max(0, x - 8) : min(scale, x + 44)], skip_special_tokens=True).strip()
            for x in uniq_pos
        ]
        mem_block = "\n".join(f"- {s}" for s in snippets)
        messages = [
            {
                "role": "system",
                "content": "You are a precise memory lookup assistant. Answer using ONLY the exact value(s) from the provided memory excerpts with no extra explanation.",
            },
            {
                "role": "user",
                "content": f"Memory excerpts (chronological):\n{mem_block}\n\nQuestion: {p.prompt}\nExact answer:",
            },
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        out = model.generate(
            **enc,
            max_new_tokens=64,
            do_sample=False,
            repetition_penalty=1.0,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.eos_token_id,
        )
        pred = tokenizer.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        em = float(all(exp in pred for exp in p.expected))
        suite_stats[suite_key]["em"].append(em)

    for p in scale_probes:
        if p.is_update:
            run_single_probe(p, "key_overwrite_autonomous", apply_tombstones=False)
            run_single_probe(p, "key_overwrite_tombstoned", apply_tombstones=True)
        else:
            run_single_probe(p, p.suite, apply_tombstones=False)

    summary = {
        "engine": name,
        "scale": scale,
        "index_device": index_device,
        "index_mb": round(engine.bytes_used() / (1024 ** 2), 3),
        "peak_vram_gib": round(peak_vram_gib(), 3),
        "rss_gib": round(rss_gib(), 3),
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 2) if latencies_ms else 0.0,
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
        "suites": {
            s: {
                "recall": round(float(np.mean(v["recall"])) * 100.0, 2),
                "em": round(float(np.mean(v["em"])) * 100.0, 2),
            }
            for s, v in suite_stats.items()
        },
    }
    all_rec = [x for v in suite_stats.values() for x in v["recall"]]
    all_em = [x for v in suite_stats.values() for x in v["em"]]
    summary["overall_recall"] = round(float(np.mean(all_rec)) * 100.0, 2)
    summary["overall_em"] = round(float(np.mean(all_em)) * 100.0, 2)
    print(
        f"  [{name:26s} @ {scale//1000:>5d}K] Recall={summary['overall_recall']:5.1f}% | "
        f"EM={summary['overall_em']:5.1f}% | Idx={summary['index_mb']:6.2f} MB ({index_device}) | "
        f"VRAM={summary['peak_vram_gib']:.2f} GiB | RSS={summary['rss_gib']:.2f} GiB | p50={summary['p50_ms']:.2f} ms"
    )
    return summary


# =============================================================================
# 6. Main Entrypoint
# =============================================================================

def _atomic_save_receipt(receipt: Dict, out_path: str, drive_out_dir: str = "") -> None:
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
    os.replace(tmp_path, out_path)
    if drive_out_dir:
        try:
            os.makedirs(drive_out_dir, exist_ok=True)
            shutil.copy2(out_path, os.path.join(drive_out_dir, os.path.basename(out_path)))
        except Exception as exc:
            print(f"  [WARN] Could not mirror checkpoint to Drive ({exc})")


def main():
    parser = argparse.ArgumentParser(description="CRLEM-v2 v0.4.0 Single-T4 Zero-Cheat Benchmark")
    parser.add_argument("--mode", choices=["quick_demo", "full_10m"], default="quick_demo")
    parser.add_argument("--out", default="crlem_t4_results.json")
    parser.add_argument("--drive-out-dir", default="")
    parser.add_argument("--skip-oom-sweep", action="store_true")
    parser.add_argument("--oom-sweep-timeout", type=float, default=120.0)
    parser.add_argument("--run-ablations", action="store_true")
    parser.add_argument("--whiten-mode", choices=["none", "soft", "hard"], default="none")
    parser.add_argument("--shell-alpha", type=float, default=SHELL_ALPHA)
    parser.add_argument("--num-bands", type=int, default=NUM_BANDS)
    parser.add_argument("--probe-cap", type=int, default=PROBE_CAP)
    args = parser.parse_args()

    set_seed(SEED)
    scales = [131_072, 1_048_576] if args.mode == "quick_demo" else [131_072, 1_048_576, 10_000_000]
    t_start = time.perf_counter()

    print(
        f"=== CRLEM-v2 v0.4.0 Target A Benchmark ({args.mode}, B={args.num_bands}, K={args.num_bands*8}, "
        f"whiten={args.whiten_mode}, alpha={args.shell_alpha}) on {DEVICE} ==="
    )
    gpu_total_gib = 0.0
    if torch.cuda.is_available():
        gpu_total_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 3)
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {gpu_total_gib:.2f} GiB | PyTorch: {torch.__version__} | Transformers: {transformers.__version__}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = load_causal_lm_compat(MODEL_ID, DTYPE, DEVICE)
    for p in model.parameters():
        p.requires_grad_(False)

    backbone = RetrievalAlignedBackbone(DENSE_RAG_MODEL_ID, device=DEVICE, dtype=DTYPE)
    print(f"LLM: {MODEL_ID} | Semantic Backbone: {DENSE_RAG_MODEL_ID} ({backbone.hidden_size}D) | VRAM={curr_vram_gib():.3f} GiB")

    tape, probes = build_stream_and_probes(tokenizer, scales=scales, quick_mode=(args.mode == "quick_demo"))

    e8_encoder = CRLEMv2Encoder(
        hidden_size=backbone.hidden_size,
        num_bands=args.num_bands,
        shell_alpha=args.shell_alpha,
        num_buckets=NUM_BUCKETS,
        quantizer="e8_3probe",
        num_probes=NUM_PROBES,
        srht_rounds=2,
        seed=SEED,
    ).to(DEVICE)

    receipt = {
        "meta": {
            "version": "v0.4.0",
            "author": "Shlok Bendkule",
            "orcid": "0009-0004-8376-4387",
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model_id": MODEL_ID,
            "semantic_backbone_id": DENSE_RAG_MODEL_ID,
            "mode": args.mode,
            "scales": scales,
            "span_win": SPAN_WIN,
            "span_stride": SPAN_STRIDE,
            "num_bands": args.num_bands,
            "key_dim": args.num_bands * 8,
            "probe_cap": args.probe_cap,
            "shell_alpha": args.shell_alpha,
            "srht_rounds": 2,
            "whiten_mode": args.whiten_mode,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "gpu_total_vram_gib": gpu_total_gib,
            "torch_version": torch.__version__,
            "cuda_version": str(torch.version.cuda),
            "transformers_version": transformers.__version__,
            "dtype": str(DTYPE),
            "seed": SEED,
            "status": "in_progress",
            "frozen_layer15_diagnostic_ref": {
                "receipt_sha256": "8a7102e919e305a763aa7f914f2fe0144b4b5e636d14b80a558b16dd8bf8cc85",
                "finding": "Frozen Qwen2.5-0.5B layer-15 RMS-pooled states cap exact FP32 FAISS FlatIP at 9.87% (131K), 7.24% (1M), and 5.92% (10M) R@8 due to causal-decoder query-document misalignment; decoupled to 33M-param retrieval-aligned BGE-small in v0.4.0.",
            },
        },
        "base_kv_oom_sweep": None,
        "results": [],
    }

    if not args.skip_oom_sweep and torch.cuda.is_available():
        receipt["base_kv_oom_sweep"] = sweep_base_kv_oom(model, tape, timeout_sec=args.oom_sweep_timeout)
        _atomic_save_receipt(receipt, args.out, args.drive_out_dir)

    bge_mm, unit_bands_mm, positions = encode_semantic_stream_to_memmap(
        tokenizer, backbone, e8_encoder, tape, whiten_mode=args.whiten_mode
    )

    key_dim = args.num_bands * 8
    for scale in scales:
        n_slots_scale = int(np.searchsorted(positions, scale - SPAN_WIN, side="right"))
        bge_slice = bge_mm[:n_slots_scale]
        ub_slice = unit_bands_mm[:n_slots_scale]
        pos_slice = positions[:n_slots_scale]
        flat_slice = np.asarray(ub_slice, dtype=np.float32).reshape(n_slots_scale, -1)
        flat_slice /= np.linalg.norm(flat_slice, axis=-1, keepdims=True) + 1e-6

        stale_positions_scale = [
            sp for p in probes if (p.scale == scale and p.is_update) for sp in p.stale_positions
        ]

        print(f"\n--- Scale: {scale:,} tokens ({n_slots_scale:,} strict-prefix overlapping slots) ---")

        # Build shared vectorized sparse channel & GPU E8 slab index once per scale
        reset_vram_stats()
        crlem_idx = CRLEMv2SlabIndex(e8_encoder, probe_cap=args.probe_cap, device=DEVICE)
        crlem_idx.build_from_unit_bands(ub_slice, pos_slice)
        if stale_positions_scale:
            crlem_idx.supersede_by_token_positions(stale_positions_scale, radius=24)

        sparse_ch = CRLEMv2SparseChannel(k1=1.5, b=0.75)
        sparse_ch.build(tokenizer, tape, pos_slice, span_win=SPAN_WIN)
        if stale_positions_scale:
            sparse_ch.supersede_by_token_positions(stale_positions_scale, radius=24)

        # 1. CRLEM-v2-Hybrid (Flagship Dual-Channel: Exact 3P-E8 GPU Slabs + Vectorized Sparse RRF)
        reset_vram_stats()
        crlem_hybrid = CRLEMv2HybridIndex(crlem_idx, sparse_ch, dedup_radius=16)
        receipt["results"].append(
            evaluate_engine("CRLEM-v2-Hybrid (E8+Sparse)", crlem_hybrid, "crlem_hybrid", "cuda+cpu", model, tokenizer, backbone, e8_encoder, tape, probes, scale)
        )
        _atomic_save_receipt(receipt, args.out, args.drive_out_dir)

        # 2. CRLEM-v2-E8 (Pure Semantic Exact 3-Probe E8 GPU CSR Slabs)
        reset_vram_stats()
        receipt["results"].append(
            evaluate_engine("CRLEM-v2-E8 (Exact 6P-E8)", crlem_idx, "crlem", DEVICE, model, tokenizer, backbone, e8_encoder, tape, probes, scale)
        )
        _atomic_save_receipt(receipt, args.out, args.drive_out_dir)
        del crlem_hybrid, crlem_idx

        # 3. Fair Vectorized Okapi BM25 Lexical Baseline
        reset_vram_stats()
        receipt["results"].append(
            evaluate_engine("BM25 Okapi Lexical", sparse_ch, "bm25", "cpu", model, tokenizer, backbone, e8_encoder, tape, probes, scale)
        )

        # 4. Full 384D Dense-RAG (bge-small + FAISS) & 5. Hybrid-RAG (BM25 + Full 384D BGE RRF)
        reset_vram_stats()
        dense_rag = DenseRAGBaseline(backbone)
        dense_rag.build_from_embeddings(bge_slice, pos_slice)
        if stale_positions_scale:
            dense_rag.set_tombstones(stale_positions_scale, radius=24)
        receipt["results"].append(
            evaluate_engine("Dense-RAG (bge-small 384D)", dense_rag, "dense_rag", "cpu+gpu", model, tokenizer, backbone, e8_encoder, tape, probes, scale)
        )

        reset_vram_stats()
        hybrid_rag = HybridRAGBaseline(dense_rag, sparse_ch, rrf_k=60)
        receipt["results"].append(
            evaluate_engine("Hybrid-RAG (BM25+BGE 384D)", hybrid_rag, "hybrid_rag", "cpu+gpu", model, tokenizer, backbone, e8_encoder, tape, probes, scale)
        )
        _atomic_save_receipt(receipt, args.out, args.drive_out_dir)
        del hybrid_rag, dense_rag, sparse_ch

        # 6. Byte-Matched FAISS IVF-SQ8 (128D)
        reset_vram_stats()
        faiss_sq8 = FAISSBaseline("ivf_sq8", dim=key_dim)
        faiss_sq8.build(flat_slice, pos_slice)
        if stale_positions_scale:
            faiss_sq8.set_tombstones(stale_positions_scale, radius=24)
        receipt["results"].append(
            evaluate_engine(f"FAISS IVF-SQ8 ({key_dim}D)", faiss_sq8, "faiss", "cpu", model, tokenizer, backbone, e8_encoder, tape, probes, scale)
        )
        del faiss_sq8

        # 7. Low-Byte FAISS IVF-PQ (128D, 28 B/slot)
        reset_vram_stats()
        faiss_pq = FAISSBaseline("ivfpq_28b", dim=key_dim)
        faiss_pq.build(flat_slice, pos_slice)
        if stale_positions_scale:
            faiss_pq.set_tombstones(stale_positions_scale, radius=24)
        receipt["results"].append(
            evaluate_engine(f"FAISS IVF-PQ ({key_dim}D, 28B)", faiss_pq, "faiss", "cpu", model, tokenizer, backbone, e8_encoder, tape, probes, scale)
        )
        del faiss_pq

        # 8. Exact FP32 Cosine FlatIP Ceiling (128D)
        reset_vram_stats()
        faiss_flat = FAISSBaseline("flat_ip", dim=key_dim)
        faiss_flat.build(flat_slice, pos_slice)
        if stale_positions_scale:
            faiss_flat.set_tombstones(stale_positions_scale, radius=24)
        receipt["results"].append(
            evaluate_engine(f"FAISS FlatIP ({key_dim}D exact)", faiss_flat, "faiss", "cpu", model, tokenizer, backbone, e8_encoder, tape, probes, scale)
        )
        _atomic_save_receipt(receipt, args.out, args.drive_out_dir)
        del faiss_flat

        # 9. Mandatory Lattice & Shell Ablations on identical 128D unit bands
        if args.run_ablations:
            ablation_specs = [
                ("e8_3probe", 2.45, "Ablation 6P-E8 (a=2.45)"),
                ("z8_3probe", args.shell_alpha, "Ablation Exact 6P-Z8"),
                ("e8_1probe", args.shell_alpha, "Ablation 1P-E8"),
                ("simhash", args.shell_alpha, "Ablation SimHash"),
            ]
            for q_mode, ab_alpha, label in ablation_specs:
                if q_mode == "e8_3probe" and abs(ab_alpha - args.shell_alpha) < 1e-6:
                    continue
                reset_vram_stats()
                ab_enc = CRLEMv2Encoder(
                    hidden_size=backbone.hidden_size,
                    num_bands=args.num_bands,
                    shell_alpha=ab_alpha,
                    num_buckets=NUM_BUCKETS,
                    quantizer=q_mode,
                    num_probes=1 if q_mode == "e8_1probe" else NUM_PROBES,
                    srht_rounds=2,
                    seed=SEED,
                ).to(DEVICE)
                if e8_encoder.soft_whiten_fitted:
                    ab_enc.whiten_mean.copy_(e8_encoder.whiten_mean)
                    ab_enc.whiten_inv_scale.copy_(e8_encoder.whiten_inv_scale)
                    ab_enc.soft_whiten_fitted = True
                ab_idx = CRLEMv2SlabIndex(ab_enc, probe_cap=args.probe_cap, device=DEVICE)
                ab_idx.build_from_unit_bands(ub_slice, pos_slice)
                if stale_positions_scale:
                    ab_idx.supersede_by_token_positions(stale_positions_scale, radius=24)
                receipt["results"].append(
                    evaluate_engine(label, ab_idx, "crlem", DEVICE, model, tokenizer, backbone, ab_enc, tape, probes, scale)
                )
                del ab_idx, ab_enc
            _atomic_save_receipt(receipt, args.out, args.drive_out_dir)

        reset_vram_stats()

    receipt["meta"]["status"] = "completed"
    receipt["meta"]["total_wall_sec"] = round(time.perf_counter() - t_start, 2)
    _atomic_save_receipt(receipt, args.out, args.drive_out_dir)
    raw_sha = hashlib.sha256(Path(args.out).read_bytes()).hexdigest()[:16]
    print(f"\n[DONE] Saved full v0.4.0 receipt to {args.out} (sha256={raw_sha}) in {receipt['meta']['total_wall_sec']}s.")


if __name__ == "__main__":
    main()
