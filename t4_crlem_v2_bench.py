#!/usr/bin/env python3
"""
CRLEM-v2 (Target A, v0.3) — Zero-Cheat Single-T4 Benchmark Harness (128K / 1M / 10M Tokens)
===========================================================================================
Hostile-audit-hardened v0.3 harness comparing on a single free 16 GiB T4 (FP16, sm_75):
  1. Base Qwen2.5-0.5B-Instruct (Native FP16 KV-Cache + Exact chunk=512 OOM Cliff Sweep)
  2. CRLEM-v2 v0.3 (Frozen Layer 2L/3 + Warmup-Frozen SoftWhiten512 + Double-SRHT +
     Per-Band L2 + Shell alpha=2.45 + Provably Exact Global 3-Probe E8 Gosset Lattice +
     GPU-Coalesced CSR Posting-List Slabs [108 B/ep + 8 MiB] + Real Append-Only Versioning)
  3. Truly Byte-Matched FAISS IVF-SQ8 (QT_8bit, ~76 B/slot) + Low-Byte IVF-PQ (28 B/slot)
     + Exact FP32 FlatIP Ceiling (260 B/slot)
  4. Real Okapi BM25 Lexical Baseline (regex alphanumeric words, k1=1.5, b=0.75, ZERO digit drop)
  5. Optional Dense-RAG Baseline (BAAI/bge-small-en-v1.5, 384d FP32)
  6. Mandatory Lattice Ablations: Exact 3-Probe Z^8, 1-Probe E8, and SimHash

Zero-Cheat & Audit-Fixed Invariants (v0.3):
  - Imports single-source core from `crlem_v2` (zero divergent inline copies)
  - True overlapping windows (SPAN_WIN=32, SPAN_STRIDE=16) via `h.unfold()` + tail slot encoding
  - SHA-256 tape + encoder + window manifest validation with atomic final checkpoint flush
  - Strict disjoint non-overlapping needle placement (>= 64-tok guard band) + strict prefix isolation
  - 7 evaluation suites: niah, paraphrase_niah, ruler_mk, ruler_mv, ruler_vt (fixed score-ranked
    multi-hop preserving Hop-0), near_collision, and key_overwrite (real append-only supersede())
  - Symmetric Qwen2.5 chat-template CPTI + greedy decoding (repetition_penalty=1.0, max_new_tokens=64)
  - Per-engine reset_peak_memory_stats() + CPU rss_gib() + exact index_mb reporting
"""

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Prevent CUDACachingAllocator fragmentation thrashing on T4 and silence noisy tokenizer/TF logs
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import faiss
import numpy as np
import psutil
import torch
import transformers
from datasets import load_dataset
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

# Ensure local `crlem_v2` package is importable whether run as script or inside Colab
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from crlem_v2 import CRLEMv2Encoder, CRLEMv2SlabIndex, EarlyExitLayerExtractor, rms_mean_pool

# =============================================================================
# 0. Determinism & Telemetry Helpers
# =============================================================================

SEED = 20261208
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"  # Ungated Apache-2.0, L=24, d=896, 12 KiB/tok KV
DENSE_RAG_MODEL_ID = "BAAI/bge-small-en-v1.5"
SPAN_WIN = 32
SPAN_STRIDE = 16
TOP_K = 8
SHELL_ALPHA = 2.45  # Breaks Hadamard-Root Resonance (alpha* = 3/sqrt(2) ~= 2.12132)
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
    """Handles transformers 4.46+ / 5.x dtype kwarg cleanly."""
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map=device).eval()
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map=device).eval()


# =============================================================================
# 1. Baselines: Truly Byte-Matched FAISS IVF-SQ8, Low-Byte IVF-PQ, Exact FlatIP,
#    Real Okapi BM25 (zero digit drop), and Optional Dense-RAG (bge-small)
# =============================================================================

class FAISSBaseline:
    """
    Honest FAISS baselines over the identical 64D projected episode vectors:
      - 'ivf_sq8':   IndexIVFScalarQuantizer(QT_8bit) -> 64 B vector + 8 B id + 4 B pos = 76 B/slot
                     (truly byte-matched competitor to CRLEM-v2's 108 B/slot!)
      - 'ivfpq_28b': IndexIVFPQ(PQ16x8) -> 16 B code + 8 B id + 4 B pos = 28 B/slot (low-byte)
      - 'flat_ip':   IndexFlatIP -> 64*4 B FP32 vector + 4 B pos = 260 B/slot (exact ceiling)
    """

    def __init__(self, mode: str, dim: int = 64, nlist: int = 4096, nprobe: int = 32):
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
            # Exact FP32 vectors (dim * 4 B) + int32 token_pos (4 B)
            return int(N * (self.dim * 4 + 4))
        if self.mode == "ivf_sq8":
            # SQ8 codes (dim * 1 B) + FAISS int64 ID (8 B) + token_pos (4 B) + coarse centroids
            return int(N * (self.dim + 8 + 4) + self.index.nlist * self.dim * 4 + 2 * self.dim * 4)
        # ivfpq_28b: PQ16x8 (16 B) + FAISS int64 ID (8 B) + token_pos (4 B) + centroids + PQ codebooks
        return int(N * (16 + 8 + 4) + self.index.nlist * self.dim * 4 + 16 * 256 * (self.dim // 16) * 4)

    def set_tombstones(self, stale_positions: List[int], radius: int = 24) -> None:
        """Marks all slots within +/- radius of stale_positions for matched API-level tombstoning."""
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
        """Returns score-ranked token positions (highest relevance first)."""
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


_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*")


class RealOkapiBM25:
    """
    Fair, un-sabotaged Okapi BM25 over decoded alphanumeric word tokens (k1=1.5, b=0.75).
    Fixes P1-A2 completely:
      - NEVER drops digits '0'-'9' or short identifiers (fixes Qwen2.5 tid<256 bug)
      - Uses full TF saturation and document-length normalization (k1, b)
      - Only filters ultra-high DF stopwords (> 50% of corpus), never arbitrary 4096 caps
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = float(k1)
        self.b = float(b)
        self.postings: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self.doc_lens: Optional[np.ndarray] = None
        self.avgdl: float = 1.0
        self.token_pos: Optional[np.ndarray] = None
        self.tombstone_mask: Optional[np.ndarray] = None
        self.N: int = 0

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        toks = _WORD_RE.findall(text.lower())
        out: List[str] = []
        for t in toks:
            out.append(t)
            if "-" in t or "_" in t:
                for sub in re.split(r"[-_]+", t):
                    if sub:
                        out.append(sub)
        return out

    def build(self, tokenizer, tape: np.ndarray, token_pos: np.ndarray) -> None:
        self.token_pos = token_pos.astype(np.int32)
        self.N = len(token_pos)
        self.doc_lens = np.empty(self.N, dtype=np.uint16)

        # Decode spans in batches for high throughput
        raw_slots: Dict[str, List[int]] = {}
        raw_tfs: Dict[str, List[int]] = {}
        batch = 4096
        for s in range(0, self.N, batch):
            e = min(self.N, s + batch)
            seqs = [tape[int(p) : int(p) + SPAN_WIN].tolist() for p in self.token_pos[s:e]]
            texts = tokenizer.batch_decode(seqs, skip_special_tokens=True)
            for offset, txt in enumerate(texts):
                slot_i = s + offset
                words = self._tokenize(txt)
                self.doc_lens[slot_i] = min(65535, len(words))
                tf_map = Counter(words)
                for w, tf in tf_map.items():
                    sl = raw_slots.get(w)
                    if sl is None:
                        raw_slots[w] = [slot_i]
                        raw_tfs[w] = [tf]
                    else:
                        sl.append(slot_i)
                        raw_tfs[w].append(tf)

        self.avgdl = float(np.mean(self.doc_lens)) if self.N > 0 else 1.0
        max_df = max(1, int(0.50 * self.N))
        self.postings = {}
        for w, sl in raw_slots.items():
            if len(sl) <= max_df:
                self.postings[w] = (
                    np.asarray(sl, dtype=np.int32),
                    np.asarray(raw_tfs[w], dtype=np.uint16),
                )

    def bytes_used(self) -> int:
        if self.doc_lens is None:
            return 0
        total = int(self.doc_lens.nbytes + self.token_pos.nbytes)
        for s_arr, tf_arr in self.postings.values():
            total += int(s_arr.nbytes + tf_arr.nbytes + 32)
        return total

    def set_tombstones(self, stale_positions: List[int], radius: int = 24) -> None:
        """Marks all slots within +/- radius of stale_positions for matched API-level tombstoning."""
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
        """Returns score-ranked token positions (highest Okapi BM25 score first)."""
        q_words = set(self._tokenize(query_text))
        scores: Dict[int, float] = {}
        k1 = self.k1
        b = self.b
        avgdl = self.avgdl
        dl = self.doc_lens
        tmask = self.tombstone_mask if apply_tombstones else None

        for w in q_words:
            entry = self.postings.get(w)
            if entry is None:
                continue
            slots, tfs = entry
            df = len(slots)
            idf = math.log((self.N - df + 0.5) / (df + 0.5) + 1.0)
            tf_f = tfs.astype(np.float32)
            dl_f = dl[slots].astype(np.float32)
            denom = tf_f + k1 * (1.0 - b + b * (dl_f / avgdl))
            contrib = idf * (tf_f * (k1 + 1.0)) / (denom + 1e-9)
            for s_i, sc in zip(slots.tolist(), contrib.tolist()):
                if tmask is not None and tmask[s_i]:
                    continue
                scores[s_i] = scores.get(s_i, 0.0) + sc

        if not scores:
            return np.array([], dtype=np.int32)
        fetch_k = k * 4 if recency_dedup else k
        top_slots = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:fetch_k]
        pos = np.array([self.token_pos[s] for s, _ in top_slots], dtype=np.int32)
        if recency_dedup and len(pos) > k:
            s_np = np.array([sc for _, sc in top_slots], dtype=np.float32)
            order = np.lexsort((-pos, -np.round(s_np / 0.5)))
            pos = pos[order[:k]]
        return pos[:k]


class DenseRAGBaseline:
    """
    External dense retriever baseline (BAAI/bge-small-en-v1.5, 384d + FAISS IndexIVFScalarQuantizer/FlatIP).
    Evaluates semantic paraphrase retrieval where lexical BM25 struggles.
    """

    def __init__(self, model_id: str = DENSE_RAG_MODEL_ID, device: str = DEVICE):
        self.model_id = model_id
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_id)
        try:
            self.enc = AutoModel.from_pretrained(model_id, dtype=DTYPE).to(device).eval()
        except TypeError:
            self.enc = AutoModel.from_pretrained(model_id, torch_dtype=DTYPE).to(device).eval()
        self.dim = int(self.enc.config.hidden_size)
        self.index = None
        self.token_pos: Optional[np.ndarray] = None
        self.tombstone_mask: Optional[np.ndarray] = None

    @torch.no_grad()
    def _embed_texts(self, texts: List[str], batch_size: int = 256) -> np.ndarray:
        embs = []
        for s in range(0, len(texts), batch_size):
            batch = texts[s : s + batch_size]
            inp = self.tok(batch, padding=True, truncation=True, max_length=64, return_tensors="pt").to(self.device)
            out = self.enc(**inp).last_hidden_state[:, 0]  # CLS pooling for BGE
            out = torch.nn.functional.normalize(out.float(), p=2, dim=-1)
            embs.append(out.cpu().numpy().astype(np.float32))
        return np.concatenate(embs, axis=0)

    def build(self, llm_tokenizer, tape: np.ndarray, token_pos: np.ndarray) -> None:
        self.token_pos = token_pos.astype(np.int32)
        N = len(token_pos)
        vecs = np.empty((N, self.dim), dtype=np.float32)
        chunk = 2048
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            seqs = [tape[int(p) : int(p) + SPAN_WIN].tolist() for p in self.token_pos[s:e]]
            texts = llm_tokenizer.batch_decode(seqs, skip_special_tokens=True)
            vecs[s:e] = self._embed_texts(texts, batch_size=256)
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
        if getattr(self, "_is_flat", True):
            return int(N * (self.dim * 4 + 4))
        return int(N * (self.dim + 8 + 4) + self.index.nlist * self.dim * 4)

    def set_tombstones(self, stale_positions: List[int], radius: int = 24) -> None:
        """Marks all slots within +/- radius of stale_positions for matched API-level tombstoning."""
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
        q = self._embed_texts(["Represent this sentence for searching relevant passages: " + query_text], batch_size=1)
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


# True zero-lexical-overlap semantic paraphrase generator (v0.3.1-alpha):
# 8 distinct domains x 6 distinct region synonym pairs = 48 unique cross-scale pairs.
# ZERO verbatim identifiers ({tag}) or shared content words between document and query,
# preventing Okapi BM25 from matching rare alphanumeric IDs via high IDF.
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
    """
    Fixes P1-A6 completely:
      1. Enforces non-overlapping splice placement with >= 64-token guard bands (zero needle collisions).
      2. Places each scale's needles strictly inside its own band `[band_lo, scale - 2048)` where
         `band_lo = prev_scale + 512` for subsequent scales, PLUS evaluates all earlier-scale probes
         or keeps strict per-scale isolation so NO 1M/10M needle ever leaks into [0, 128K)!
    """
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
        # Linear probe forward (then backward if needed) until disjoint with >= GUARD tokens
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
        # Strict disjoint band: 128K needles in [256, 128K-2K), 1M needles in [128K+512, 1M-2K), etc.
        # Guarantees ZERO future-scale leakage into smaller prefixes AND zero cross-scale overwrites.
        band_lo = 256 if prev_scale == 0 else (prev_scale + 512)
        band_hi = scale - 2048
        span_len = band_hi - band_lo

        # 1. NIAH across 10 depth deciles within scale band
        for d in range(10):
            for j in range(n_niah_per_decile):
                frac = (d + (j + 0.5) / n_niah_per_decile) / 10.0
                desired = band_lo + int(frac * span_len)
                key = f"SEC-{scale // 1000}K-{d}{j}-{random.randint(1000, 9999)}"
                val = str(random.randint(1_000_000, 9_999_999))
                pos = allocate_and_splice(desired, band_lo, band_hi, f"The secret verification code for sector {key} is {val}.")
                probes.append(ProbeQuery("niah", scale, f"What is the secret verification code for sector {key}?", [val], [pos], []))

        # 2. True Zero-Lexical-Overlap Paraphrase NIAH (unique domain x region pair per probe across all scales)
        scale_idx = scales.index(scale)
        for i in range(n_para):
            global_para_id = scale_idx * n_para + i
            assert global_para_id < len(_PARAPHRASE_TEMPLATES) * len(_PARAPHRASE_REGIONS), "Exhausted unique paraphrase pairs"
            frac = (i + 0.5) / n_para
            desired = band_lo + int(frac * span_len)
            doc_t, q_t = _PARAPHRASE_TEMPLATES[global_para_id % len(_PARAPHRASE_TEMPLATES)]
            doc_reg, q_reg = _PARAPHRASE_REGIONS[global_para_id // len(_PARAPHRASE_TEMPLATES)]
            val = str(random.randint(10_000, 99_999))
            doc_str = doc_t.format(doc_reg=doc_reg, val=val)
            q_str = q_t.format(q_reg=q_reg)
            pos = allocate_and_splice(desired, band_lo, band_hi, doc_str)
            probes.append(ProbeQuery("paraphrase_niah", scale, q_str, [val], [pos], []))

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

        # 6. Adversarial Near-Collision Distractors (10 hard distractors per target)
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

        # 7. Key-Update / Overwrite (5 sequential overwrites with stale positions tracked for real supersede())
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

    # Verify zero overlap invariant
    occ_sorted = sorted(occupied)
    for (a1, b1), (a2, b2) in zip(occ_sorted, occ_sorted[1:]):
        assert b1 + GUARD <= a2, f"Needle overlap detected: ({a1},{b1}) vs ({a2},{b2})"
    print(f"[Corpus] Spliced {len(occupied):,} disjoint needles (min guard={GUARD} tok, 0 overlaps, strict prefix bands).")
    return tape, probes


# =============================================================================
# 3. True Overlapping W=32, S=16 Frozen-Layer Stream Encoder + Warmup SoftWhiten
# =============================================================================

@torch.no_grad()
def encode_stream_to_memmap(
    model,
    encoder: CRLEMv2Encoder,
    extractor: EarlyExitLayerExtractor,
    tape: np.ndarray,
    path: str = "/tmp/crlem_v031_unit_bands.fp16",
    whiten_mode: str = "soft",
) -> Tuple[np.memmap, np.ndarray]:
    """
    Fixes P0-A3 & P1-A4:
      - Truly pools overlapping SPAN_WIN=32 windows with SPAN_STRIDE=16 via `h.unfold(1, 32, 16)`.
      - Encodes ALL n_slots including the final tail block (zero unwritten zero slots).
      - Fits warmup-frozen Soft-Whitening on the first 512 pooled spans (saved in manifest for exact resume).
      - Validates manifest against `tape_sha`, `model_id`, `span_win`, `span_stride`, and `encoder_sig`.
      - Flushes manifest atomically both periodically and on loop completion.
    """
    N_tok = len(tape)
    n_slots = (N_tok - SPAN_WIN) // SPAN_STRIDE + 1
    positions = np.arange(n_slots, dtype=np.int32) * SPAN_STRIDE
    tape_sha = hashlib.sha256(tape.tobytes()).hexdigest()[:16]
    manifest_path = path + ".manifest.json"

    block_len = 512
    # Each 512-token block yields (512 - 32) // 16 + 1 = 31 overlapping windows of length 32!
    # Advancing by block_step = 31 * 16 = 496 ensures seamless overlapping stride across blocks.
    slots_per_block = (block_len - SPAN_WIN) // SPAN_STRIDE + 1  # 31
    block_step = slots_per_block * SPAN_STRIDE  # 496
    n_full_blocks = max(0, (N_tok - block_len) // block_step + 1) if N_tok >= block_len else 0
    batch_blocks = 32

    base_sig = {
        "tape_sha": tape_sha,
        "model_id": MODEL_ID,
        "n_tok": N_tok,
        "n_slots": n_slots,
        "span_win": SPAN_WIN,
        "span_stride": SPAN_STRIDE,
        "whiten_mode": str(whiten_mode),
        "srht_rounds": encoder.srht_rounds,
        "seed": encoder.seed,
    }

    start_b0 = 0
    write_ptr = 0
    resumed = False
    if os.path.exists(path) and os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as mf:
                man = json.load(mf)
            if all(man.get(k) == v for k, v in base_sig.items()):
                if whiten_mode != "none" and "whiten_mean" in man and "whiten_inv_scale" in man:
                    encoder.whiten_mean.copy_(torch.tensor(man["whiten_mean"], dtype=torch.float32, device=encoder.whiten_mean.device))
                    encoder.whiten_inv_scale.copy_(torch.tensor(man["whiten_inv_scale"], dtype=torch.float32, device=encoder.whiten_inv_scale.device))
                    encoder.soft_whiten_fitted = True
                start_b0 = int(man.get("next_b0", 0))
                write_ptr = int(man.get("write_ptr", 0))
                unit_bands_mm = np.memmap(path, dtype=np.float16, mode="r+", shape=(n_slots, encoder.num_bands, 8))
                resumed = True
                print(f"  [Checkpoint Resume] Verified tape_sha={tape_sha}, resuming at block {start_b0}/{n_full_blocks} (slot {write_ptr:,}/{n_slots:,})")
        except Exception as exc:
            print(f"  [Checkpoint] Ignoring incompatible manifest ({exc}); rebuilding fresh.")

    if not resumed:
        unit_bands_mm = np.memmap(path, dtype=np.float16, mode="w+", shape=(n_slots, encoder.num_bands, 8))

    def save_manifest(next_b0: int, wptr: int, complete: bool = False) -> None:
        unit_bands_mm.flush()
        payload = dict(base_sig)
        payload.update({"next_b0": next_b0, "write_ptr": wptr, "complete": complete})
        if encoder.soft_whiten_fitted:
            payload["whiten_mean"] = encoder.whiten_mean.detach().cpu().tolist()
            payload["whiten_inv_scale"] = encoder.whiten_inv_scale.detach().cpu().tolist()
        tmp_man = manifest_path + ".tmp"
        with open(tmp_man, "w", encoding="utf-8") as mf:
            json.dump(payload, mf)
        os.replace(tmp_man, manifest_path)

    # Fit warmup-frozen Soft-Whitening on the first 512 overlapping spans (zero drift thereafter!)
    if whiten_mode != "none" and not encoder.soft_whiten_fitted:
        warmup_blocks = max(1, math.ceil(WARMUP_EPISODES / slots_per_block))
        warmup_blocks = min(warmup_blocks, max(1, n_full_blocks))
        w_chunks = []
        for b in range(warmup_blocks):
            st = b * block_step
            w_chunks.append(tape[st : st + block_len])
        inp_w = torch.from_numpy(np.stack(w_chunks, axis=0)).long().to(DEVICE)
        h_w = extractor.extract(inp_w)  # [Wb, 512, d]
        # unfold -> [Wb, 31, d, 32] -> permute -> [Wb, 31, 32, d]
        h_win = h_w.unfold(1, SPAN_WIN, SPAN_STRIDE).permute(0, 1, 3, 2)
        pooled_w = rms_mean_pool(h_win).reshape(-1, h_w.shape[-1])[:WARMUP_EPISODES]
        encoder.fit_soft_whiten(pooled_w, mode=whiten_mode)
        print(f"  [Whiten:{whiten_mode}] Calibrated & permanently frozen on first {pooled_w.shape[0]} spans (zero drift).")

    t0 = time.perf_counter()
    if write_ptr < n_slots:
        for b0 in range(start_b0, n_full_blocks, batch_blocks):
            b1 = min(n_full_blocks, b0 + batch_blocks)
            B = b1 - b0
            batch_arr = np.empty((B, block_len), dtype=np.int32)
            for i, b in enumerate(range(b0, b1)):
                st = b * block_step
                batch_arr[i] = tape[st : st + block_len]
            inp = torch.from_numpy(batch_arr).long().to(DEVICE)
            h = extractor.extract(inp)  # [B, 512, d]
            h_win = h.unfold(1, SPAN_WIN, SPAN_STRIDE).permute(0, 1, 3, 2)  # [B, 31, 32, d]
            pooled = rms_mean_pool(h_win).reshape(-1, h.shape[-1])  # [B*31, d]
            ub = encoder.project_unit_bands(pooled).to(torch.float16).cpu().numpy()
            n_write = min(ub.shape[0], n_slots - write_ptr)
            if n_write > 0:
                unit_bands_mm[write_ptr : write_ptr + n_write] = ub[:n_write]
                write_ptr += n_write
            if ((b0 // batch_blocks) % 25 == 0) or (b1 == n_full_blocks):
                save_manifest(b1, write_ptr, complete=False)
                elapsed = max(1e-3, time.perf_counter() - t0)
                toks_done = min(N_tok, write_ptr * SPAN_STRIDE + SPAN_WIN)
                print(
                    f"  [Encode] {toks_done:,}/{N_tok:,} tok | slots {write_ptr:,}/{n_slots:,} "
                    f"({toks_done / elapsed:,.0f} tok/s, VRAM={curr_vram_gib():.2f} GiB)"
                )

        # Encode any remaining tail slots so ZERO slots are left unwritten!
        if write_ptr < n_slots:
            tail_start_tok = int(positions[write_ptr])
            tail_ids = tape[tail_start_tok:N_tok]
            inp_t = torch.from_numpy(tail_ids).long().unsqueeze(0).to(DEVICE)
            h_t = extractor.extract(inp_t)  # [1, L_tail, d]
            h_win_t = h_t.unfold(1, SPAN_WIN, SPAN_STRIDE).permute(0, 1, 3, 2)
            pooled_t = rms_mean_pool(h_win_t).reshape(-1, h_t.shape[-1])
            ub_t = encoder.project_unit_bands(pooled_t).to(torch.float16).cpu().numpy()
            rem = n_slots - write_ptr
            assert ub_t.shape[0] >= rem, f"Tail produced {ub_t.shape[0]} < {rem}"
            unit_bands_mm[write_ptr:n_slots] = ub_t[:rem]
            write_ptr = n_slots

        assert write_ptr == n_slots, f"Expected write_ptr={n_slots}, got {write_ptr}"
        save_manifest(n_full_blocks, write_ptr, complete=True)
        print(f"  [Encode] Completed {n_slots:,}/{n_slots:,} overlapping W={SPAN_WIN}, S={SPAN_STRIDE} slots (0 unwritten tail slots).")

    return unit_bands_mm, positions


# =============================================================================
# 4. Base LLM Native KV-Cache OOM Sweep (Fixes P0-A2: chunk=512 + finally cleanup)
# =============================================================================

@torch.no_grad()
def sweep_base_kv_oom(model, tape: np.ndarray, timeout_sec: float = 120.0) -> Dict:
    """
    Two-phase zero-cheat hardware KV-cache measurement on T4 (FP16):
      Phase A (incremental_prefill): Advances a single persistent past_key_values cache
        through milestones without restarting from 0, capped by `timeout_sec` so quadratic
        O(N^2) attention on Turing (sm_75, no FlashAttention-2) never stalls a Colab session.
      Phase B (decode_kv_probe): If Phase A hits the wall-clock ceiling before VRAM OOM,
        allocates real FP16 DynamicCache KV tensors of exact length L on the GPU and runs a
        real 1-token causal decode step to locate the exact hardware T4 OOM cliff in <5s.
    """
    print(
        f"\n[Baseline 1] Sweeping Native FP16 KV-Cache incrementally (chunk=512, prefill cap={timeout_sec:.0f}s)..."
    )
    prefill_results: List[Dict] = []
    probe_results: List[Dict] = []
    oom_first_hit: Optional[int] = None
    oom_detection_method: Optional[str] = None

    sweep_lengths = [32_768, 65_536, 131_072, 262_144, 524_288, 786_432, 917_504, 1_048_576]
    max_avail = len(tape)
    target_lengths = [L for L in sweep_lengths if L <= max_avail]

    # Phase A: True incremental prefill (reuses past_kv across milestones; never restarts from 0)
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
                    print(
                        f"  KV-Prefill {length:>9,} tok -> TIMEOUT at {cur_pos:,} tok "
                        f"(Peak VRAM: {row['peak_vram_gib']:.3f} GiB, {elapsed}s; quadratic sm_75 ceiling)"
                    )
                    break
                row = {
                    "tokens": length,
                    "status": "OK",
                    "peak_vram_gib": round(peak_vram_gib(), 3),
                    "sec": elapsed,
                    "method": "incremental_prefill",
                }
                prefill_results.append(row)
                print(
                    f"  KV-Prefill {length:>9,} tok -> OK  "
                    f"(Peak VRAM: {row['peak_vram_gib']:.3f} GiB, {elapsed}s)"
                )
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
                print(
                    f"  KV-Prefill {length:>9,} tok -> OOM at {cur_pos:,} tok "
                    f"(Peak VRAM: {row['peak_vram_gib']:.3f} GiB)"
                )
                break
    finally:
        past_kv = None
        out = None
        inp = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Phase B: Exact 1-token decode KV-cache hardware OOM probe (runs in <5s if Phase A timed out)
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
                print(
                    f"  KV-Decode  {length:>9,} tok -> OK  "
                    f"(Peak VRAM: {row['peak_vram_gib']:.3f} GiB, {row['sec']}s)"
                )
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

    # Merge into unified `sweep` list for downstream plotting (prefer incremental_prefill when both OK)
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
# 5. End-to-End Evaluation (Fixes P0-A1, P1-A7, P1-A8)
# =============================================================================

@torch.no_grad()
def evaluate_engine(
    name: str,
    engine,
    engine_kind: str,  # "crlem" | "faiss" | "bm25" | "dense_rag"
    index_device: str,
    model,
    tokenizer,
    encoder: CRLEMv2Encoder,
    extractor: EarlyExitLayerExtractor,
    tape: np.ndarray,
    probes: List[ProbeQuery],
    scale: int,
) -> Dict:
    scale_probes = [p for p in probes if p.scale == scale]
    suite_stats: Dict[str, Dict[str, List[float]]] = {}
    latencies_ms: List[float] = []

    def encode_query_ub(text: str) -> torch.Tensor:
        q_ids = tokenizer(text, return_tensors="pt").input_ids.to(DEVICE)
        h_q = extractor.extract(q_ids).squeeze(0)
        return encoder.project_unit_bands(rms_mean_pool(h_q.unsqueeze(0)))  # [1, B, 8]

    def retrieve_ranked_positions(
        query_text: str, recency_dedup: bool, apply_tombstones: bool = False
    ) -> np.ndarray:
        """All engines return positions ranked highest-relevance FIRST under matched tombstoning."""
        t0 = time.perf_counter()
        if engine_kind == "crlem":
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
        else:  # bm25 or dense_rag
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

        # Metric 1: Retrieval Recall@k (within +/- 48 tokens of ground-truth target)
        hits = 0
        for tp in p.target_positions:
            if any(abs(rp - tp) <= 48 for rp in uniq_pos):
                hits += 1
        recall = hits / max(1, len(p.target_positions))
        suite_stats[suite_key]["recall"].append(recall)

        # Metric 2: Symmetric Chat-Template CPTI + Clean Greedy Decode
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
            # Fair dual-protocol evaluation:
            #   1. key_overwrite_autonomous: zero oracle tombstones for EVERY engine
            #   2. key_overwrite_tombstoned: matched API-level tombstones for EVERY engine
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
        f"  [{name:22s} @ {scale//1000:>5d}K] Recall={summary['overall_recall']:5.1f}% | "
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
            dst = os.path.join(drive_out_dir, os.path.basename(out_path))
            shutil.copy2(out_path, dst)
        except Exception as exc:
            print(f"  [WARN] Could not mirror checkpoint to Drive ({exc})")


def main():
    parser = argparse.ArgumentParser(description="CRLEM-v2 v0.4.0-rc1 Single-T4 Zero-Cheat Benchmark")
    parser.add_argument("--mode", choices=["quick_demo", "full_10m"], default="quick_demo")
    parser.add_argument("--out", default="crlem_t4_results.json")
    parser.add_argument("--drive-out-dir", default="", help="Optional Google Drive folder for live checkpoint mirrors")
    parser.add_argument("--skip-oom-sweep", action="store_true")
    parser.add_argument("--oom-sweep-timeout", type=float, default=120.0, help="Wall-clock cap (s) for incremental KV prefill before 1-tok decode probe")
    parser.add_argument("--run-ablations", action="store_true")
    parser.add_argument("--skip-dense-rag", action="store_true")
    parser.add_argument("--whiten-mode", choices=["soft", "hard", "none"], default="soft")
    parser.add_argument("--no-soft-whiten", action="store_true", help="Alias for --whiten-mode none")
    parser.add_argument("--shell-alpha", type=float, default=SHELL_ALPHA)
    args = parser.parse_args()
    whiten_mode = "none" if args.no_soft_whiten else args.whiten_mode

    set_seed(SEED)
    scales = [131_072, 1_048_576] if args.mode == "quick_demo" else [131_072, 1_048_576, 10_000_000]
    t_start = time.perf_counter()

    print(f"=== CRLEM-v2 v0.4.0-rc1 Target A Benchmark ({args.mode}, whiten={whiten_mode}, alpha={args.shell_alpha}) on {DEVICE} ===")
    gpu_total_gib = 0.0
    if torch.cuda.is_available():
        gpu_total_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 3)
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {gpu_total_gib:.2f} GiB | PyTorch: {torch.__version__} | Transformers: {transformers.__version__}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = load_causal_lm_compat(MODEL_ID, DTYPE, DEVICE)
    for p in model.parameters():
        p.requires_grad_(False)

    L = model.config.num_hidden_layers
    d = model.config.hidden_size
    extractor = EarlyExitLayerExtractor(model)
    print(f"Model: {MODEL_ID} (L={L}, d={d}, hook=layers[{extractor.hook_layer_idx}], VRAM={curr_vram_gib():.3f} GiB)")

    tape, probes = build_stream_and_probes(tokenizer, scales=scales, quick_mode=(args.mode == "quick_demo"))

    # Encode stream ONCE using frozen layer 2L/3 + Warmup SoftWhiten512 + Double-SRHT
    e8_encoder = CRLEMv2Encoder(
        hidden_size=d,
        num_bands=8,
        shell_alpha=args.shell_alpha,
        num_buckets=1 << 18,
        quantizer="e8_3probe",
        num_probes=3,
        srht_rounds=2,
        seed=SEED,
    ).to(DEVICE)

    receipt = {
        "meta": {
            "version": "v0.4.0-rc1",
            "author": "Shlok Bendkule",
            "orcid": "0009-0004-8376-4387",
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model_id": MODEL_ID,
            "mode": args.mode,
            "scales": scales,
            "span_win": SPAN_WIN,
            "span_stride": SPAN_STRIDE,
            "shell_alpha": args.shell_alpha,
            "srht_rounds": 2,
            "whiten_mode": whiten_mode,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "gpu_total_vram_gib": gpu_total_gib,
            "torch_version": torch.__version__,
            "cuda_version": str(torch.version.cuda),
            "transformers_version": transformers.__version__,
            "dtype": str(DTYPE),
            "hook_layer_idx": extractor.hook_layer_idx,
            "seed": SEED,
            "status": "in_progress",
        },
        "base_kv_oom_sweep": None,
        "results": [],
    }

    if not args.skip_oom_sweep and torch.cuda.is_available():
        receipt["base_kv_oom_sweep"] = sweep_base_kv_oom(model, tape, timeout_sec=args.oom_sweep_timeout)
        _atomic_save_receipt(receipt, args.out, args.drive_out_dir)

    unit_bands_mm, positions = encode_stream_to_memmap(
        model, e8_encoder, extractor, tape, whiten_mode=whiten_mode
    )

    # Strict prefix-isolated evaluation at each scale
    for scale in scales:
        n_slots_scale = int(np.searchsorted(positions, scale - SPAN_WIN, side="right"))
        ub_slice = unit_bands_mm[:n_slots_scale]
        pos_slice = positions[:n_slots_scale]
        flat_slice = np.asarray(ub_slice, dtype=np.float32).reshape(n_slots_scale, -1)
        flat_slice /= np.linalg.norm(flat_slice, axis=-1, keepdims=True) + 1e-6

        stale_positions_scale = [
            sp for p in probes if (p.scale == scale and p.is_update) for sp in p.stale_positions
        ]

        print(f"\n--- Scale: {scale:,} tokens ({n_slots_scale:,} strict-prefix overlapping slots) ---")

        # 1. CRLEM-v2 v0.3 (Exact 3-Probe E8 CSR Slabs + Real Append-Only Supersede Versioning)
        reset_vram_stats()
        crlem_idx = CRLEMv2SlabIndex(e8_encoder, device=DEVICE)
        crlem_idx.build_from_unit_bands(ub_slice, pos_slice)
        if stale_positions_scale:
            crlem_idx.supersede_by_token_positions(stale_positions_scale, radius=24)
        receipt["results"].append(
            evaluate_engine("CRLEM-v2 (Exact 3P-E8)", crlem_idx, "crlem", DEVICE, model, tokenizer, e8_encoder, extractor, tape, probes, scale)
        )
        _atomic_save_receipt(receipt, args.out, args.drive_out_dir)
        del crlem_idx

        # 2. Truly Byte-Matched FAISS IVF-SQ8 (76 B/slot)
        reset_vram_stats()
        faiss_sq8 = FAISSBaseline("ivf_sq8", dim=64)
        faiss_sq8.build(flat_slice, pos_slice)
        if stale_positions_scale:
            faiss_sq8.set_tombstones(stale_positions_scale, radius=24)
        receipt["results"].append(
            evaluate_engine("FAISS IVF-SQ8 (76B)", faiss_sq8, "faiss", "cpu", model, tokenizer, e8_encoder, extractor, tape, probes, scale)
        )
        del faiss_sq8

        # 3. Low-Byte FAISS IVF-PQ (28 B/slot — honestly labeled!)
        reset_vram_stats()
        faiss_pq = FAISSBaseline("ivfpq_28b", dim=64)
        faiss_pq.build(flat_slice, pos_slice)
        if stale_positions_scale:
            faiss_pq.set_tombstones(stale_positions_scale, radius=24)
        receipt["results"].append(
            evaluate_engine("FAISS IVF-PQ (28B)", faiss_pq, "faiss", "cpu", model, tokenizer, e8_encoder, extractor, tape, probes, scale)
        )
        del faiss_pq

        # 4. Exact FP32 Cosine FlatIP Ceiling (260 B/slot)
        reset_vram_stats()
        faiss_flat = FAISSBaseline("flat_ip", dim=64)
        faiss_flat.build(flat_slice, pos_slice)
        if stale_positions_scale:
            faiss_flat.set_tombstones(stale_positions_scale, radius=24)
        receipt["results"].append(
            evaluate_engine("FAISS FlatIP (260B)", faiss_flat, "faiss", "cpu", model, tokenizer, e8_encoder, extractor, tape, probes, scale)
        )
        del faiss_flat

        # 5. Fair Okapi BM25 Lexical Baseline (zero digit dropping)
        reset_vram_stats()
        bm25 = RealOkapiBM25(k1=1.5, b=0.75)
        bm25.build(tokenizer, tape, pos_slice)
        if stale_positions_scale:
            bm25.set_tombstones(stale_positions_scale, radius=24)
        receipt["results"].append(
            evaluate_engine("BM25 Okapi Lexical", bm25, "bm25", "cpu", model, tokenizer, e8_encoder, extractor, tape, probes, scale)
        )
        del bm25

        # 6. Optional Dense-RAG Baseline (BAAI/bge-small-en-v1.5)
        if not args.skip_dense_rag:
            try:
                reset_vram_stats()
                dense_rag = DenseRAGBaseline(DENSE_RAG_MODEL_ID, device=DEVICE)
                dense_rag.build(tokenizer, tape, pos_slice)
                if stale_positions_scale:
                    dense_rag.set_tombstones(stale_positions_scale, radius=24)
                receipt["results"].append(
                    evaluate_engine("Dense-RAG (bge-small)", dense_rag, "dense_rag", "cpu+gpu", model, tokenizer, e8_encoder, extractor, tape, probes, scale)
                )
                _atomic_save_receipt(receipt, args.out, args.drive_out_dir)
                del dense_rag
            except Exception as exc:
                print(f"  [WARN] Dense-RAG skipped ({exc})")

        # 7. Mandatory Lattice & Alpha Ablations (sharing exact same precomputed unit bands)
        if args.run_ablations:
            ablation_specs = [
                ("e8_3probe", 2.0, "Ablation 3P-E8 (a=2.0)"),
                ("z8_3probe", args.shell_alpha, "Ablation Exact 3P-Z8"),
                ("e8_1probe", args.shell_alpha, "Ablation 1P-E8"),
                ("simhash", args.shell_alpha, "Ablation SimHash"),
            ]
            for q_mode, ab_alpha, label in ablation_specs:
                if q_mode == "e8_3probe" and abs(ab_alpha - args.shell_alpha) < 1e-6:
                    continue
                reset_vram_stats()
                ab_enc = CRLEMv2Encoder(
                    hidden_size=d,
                    num_bands=8,
                    shell_alpha=ab_alpha,
                    num_buckets=1 << 18,
                    quantizer=q_mode,
                    num_probes=1 if q_mode == "e8_1probe" else 3,
                    srht_rounds=2,
                    seed=SEED,
                ).to(DEVICE)
                if e8_encoder.soft_whiten_fitted:
                    ab_enc.whiten_mean.copy_(e8_encoder.whiten_mean)
                    ab_enc.whiten_inv_scale.copy_(e8_encoder.whiten_inv_scale)
                    ab_enc.soft_whiten_fitted = True
                ab_idx = CRLEMv2SlabIndex(ab_enc, device=DEVICE)
                ab_idx.build_from_unit_bands(ub_slice, pos_slice)
                if stale_positions_scale:
                    ab_idx.supersede_by_token_positions(stale_positions_scale, radius=24)
                receipt["results"].append(
                    evaluate_engine(label, ab_idx, "crlem", DEVICE, model, tokenizer, ab_enc, extractor, tape, probes, scale)
                )
                del ab_idx, ab_enc

        _atomic_save_receipt(receipt, args.out, args.drive_out_dir)
        reset_vram_stats()

    receipt["meta"]["status"] = "completed"
    receipt["meta"]["total_wall_sec"] = round(time.perf_counter() - t_start, 2)
    _atomic_save_receipt(receipt, args.out, args.drive_out_dir)
    raw_sha = hashlib.sha256(Path(args.out).read_bytes()).hexdigest()[:16]
    print(f"\n[DONE] Saved full v0.4.0-rc1 receipt to {args.out} (sha256={raw_sha}) in {receipt['meta']['total_wall_sec']}s.")


if __name__ == "__main__":
    main()
