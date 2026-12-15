"""
CRLEM-v2 v0.4.0 Dual-Channel Hybrid Memory:
  - Channel 1: Exact 6-Probe E8 Gosset Lattice GPU CSR Slab Index (semantic/paraphrase recall)
  - Channel 2: Vectorized Append-Only Versioned Sparse Lexical Channel (exact-ID/code recall)
  - Fusion: Parameter-free Deduplicated Balanced Interleaving (stride-16 window dedup)
    with unified append-only monotonic versioning (supersede() atomically hides stale
    records across BOTH channels).
"""
import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np
import torch
from .slab_index import CRLEMv2SlabIndex

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*")


def tokenize_alnum(text: str) -> List[str]:
    """Alphanumeric word tokenizer preserving digits and hyphen/underscore subtokens."""
    toks = _WORD_RE.findall(text.lower())
    out: List[str] = []
    for t in toks:
        out.append(t)
        if "-" in t or "_" in t:
            for sub in re.split(r"[-_]+", t):
                if sub:
                    out.append(sub)
    return out


def dedup_balanced_fuse(
    sparse_pos: np.ndarray,
    dense_pos: np.ndarray,
    k: int = 8,
    dedup_radius: int = 16,
) -> np.ndarray:
    """
    Parameter-free deduplicated balanced interleaving across sparse lexical and
    dense semantic channels:
      - Deduplicates adjacent overlapping stride-16 windows (|p - kept| <= dedup_radius)
        so duplicate spans of the same needle never consume multiple top-k slots.
      - Interleaves (sparse[0], dense[0], sparse[1], dense[1], ...) so neither
        channel can crowd out the other's top matches (eliminating the RRF
        overlap-distractor failure mode on exact IDs and zero-overlap paraphrases).
    """
    def _dedup_list(arr: np.ndarray) -> List[int]:
        out: List[int] = []
        for p in arr.tolist():
            if not any(abs(p - prev) <= dedup_radius for prev in out):
                out.append(int(p))
        return out

    sp = _dedup_list(sparse_pos)
    dn = _dedup_list(dense_pos)

    fused: List[int] = []
    i, j = 0, 0
    while len(fused) < k and (i < len(sp) or j < len(dn)):
        if i < len(sp):
            cand = sp[i]
            i += 1
            if not any(abs(cand - prev) <= dedup_radius for prev in fused):
                fused.append(cand)
                if len(fused) >= k:
                    break
        if j < len(dn):
            cand = dn[j]
            j += 1
            if not any(abs(cand - prev) <= dedup_radius for prev in fused):
                fused.append(cand)
    return np.array(fused[:k], dtype=np.int32)


class CRLEMv2SparseChannel:
    """
    Vectorized Okapi BM25 sparse channel (k1=1.5, b=0.75, zero digit drop) with
    real append-only monotonic versioning matching CRLEMv2SlabIndex.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = float(k1)
        self.b = float(b)
        self.postings: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self.doc_lens: Optional[np.ndarray] = None
        self.avgdl: float = 1.0
        self.token_pos: Optional[np.ndarray] = None
        self.version_created: Optional[np.ndarray] = None
        self.version_superseded: Optional[np.ndarray] = None
        self.current_version: int = 0
        self.N: int = 0

    def build_from_texts(self, texts: List[str], token_pos: np.ndarray) -> None:
        self.token_pos = np.asarray(token_pos, dtype=np.int32)
        self.N = len(self.token_pos)
        self.doc_lens = np.empty(self.N, dtype=np.uint16)
        raw_slots: Dict[str, List[int]] = {}
        raw_tfs: Dict[str, List[int]] = {}

        for slot_i, txt in enumerate(texts):
            words = tokenize_alnum(txt)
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

        self._finalize_postings(raw_slots, raw_tfs)

    def build(self, tokenizer, tape: np.ndarray, token_pos: np.ndarray, span_win: int = 32) -> None:
        self.token_pos = np.asarray(token_pos, dtype=np.int32)
        self.N = len(self.token_pos)
        self.doc_lens = np.empty(self.N, dtype=np.uint16)
        raw_slots: Dict[str, List[int]] = {}
        raw_tfs: Dict[str, List[int]] = {}
        batch = 4096

        for s in range(0, self.N, batch):
            e = min(self.N, s + batch)
            seqs = [tape[int(p) : int(p) + span_win].tolist() for p in self.token_pos[s:e]]
            texts = tokenizer.batch_decode(seqs, skip_special_tokens=True)
            for offset, txt in enumerate(texts):
                slot_i = s + offset
                words = tokenize_alnum(txt)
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

        self._finalize_postings(raw_slots, raw_tfs)

    def _finalize_postings(
        self,
        raw_slots: Dict[str, List[int]],
        raw_tfs: Dict[str, List[int]],
    ) -> None:
        self.avgdl = float(np.mean(self.doc_lens)) if self.N > 0 else 1.0
        max_df = max(1, int(0.50 * self.N))
        self.postings = {}
        for w, sl in raw_slots.items():
            if len(sl) <= max_df:
                self.postings[w] = (
                    np.asarray(sl, dtype=np.int32),
                    np.asarray(raw_tfs[w], dtype=np.uint16),
                )
        self.current_version = 1
        self.version_created = np.ones(self.N, dtype=np.int32)
        self.version_superseded = np.full(self.N, 0x7FFFFFFF, dtype=np.int32)

    def supersede_episodes(self, ep_ids: Iterable[int]) -> int:
        ids = list(ep_ids)
        if not ids:
            return self.current_version
        self.current_version += 1
        idx = np.asarray(ids, dtype=np.int64)
        self.version_superseded[idx] = np.minimum(self.version_superseded[idx], self.current_version)
        return self.current_version

    def supersede_by_token_positions(self, stale_positions: Iterable[int], radius: int = 24) -> int:
        if self.token_pos is None:
            raise RuntimeError("Sparse channel is not built")
        stale_ids: List[int] = []
        for pos in stale_positions:
            lo = int(np.searchsorted(self.token_pos, pos - radius, side="left"))
            hi = int(np.searchsorted(self.token_pos, pos + radius, side="right"))
            if hi > lo:
                stale_ids.extend(range(lo, hi))
        return self.supersede_episodes(sorted(set(stale_ids)))

    def bytes_used(self) -> int:
        if self.doc_lens is None or self.token_pos is None:
            return 0
        total = int(
            self.doc_lens.nbytes
            + self.token_pos.nbytes
            + self.version_created.nbytes
            + self.version_superseded.nbytes
        )
        for s_arr, tf_arr in self.postings.values():
            total += int(s_arr.nbytes + tf_arr.nbytes + 32)
        return total

    def search_with_scores(
        self,
        query_text: str,
        k: int = 8,
        recency_dedup: bool = False,
        as_of_version: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.N == 0 or self.token_pos is None:
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

        q_words = set(tokenize_alnum(query_text))
        matched_slots: List[np.ndarray] = []
        matched_contribs: List[np.ndarray] = []
        k1 = self.k1
        b = self.b
        avgdl = self.avgdl
        dl = self.doc_lens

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
            contrib = (idf * (tf_f * (k1 + 1.0)) / (denom + 1e-9)).astype(np.float32)
            matched_slots.append(slots)
            matched_contribs.append(contrib)

        if not matched_slots:
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

        all_slots = np.concatenate(matched_slots)
        all_contribs = np.concatenate(matched_contribs)

        uniq_slots, inv = np.unique(all_slots, return_inverse=True)
        agg_scores = np.zeros(len(uniq_slots), dtype=np.float32)
        np.add.at(agg_scores, inv, all_contribs)

        ver = self.current_version if as_of_version is None else int(as_of_version)
        alive = (self.version_created[uniq_slots] <= ver) & (self.version_superseded[uniq_slots] > ver)
        uniq_slots = uniq_slots[alive]
        agg_scores = agg_scores[alive]
        if len(uniq_slots) == 0:
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

        fetch_k = min(k * 4 if recency_dedup else k, len(uniq_slots))
        if fetch_k < len(uniq_slots):
            part = np.argpartition(-agg_scores, fetch_k - 1)[:fetch_k]
            order = part[np.argsort(-agg_scores[part])]
        else:
            order = np.argsort(-agg_scores)

        top_slots = uniq_slots[order]
        top_scores = agg_scores[order]
        pos = self.token_pos[top_slots]
        if recency_dedup and len(pos) > k:
            r_ord = np.lexsort((-pos, -np.round(top_scores / 0.5)))
            pos = pos[r_ord[:k]]
            top_scores = top_scores[r_ord[:k]]
        return pos[:k], top_scores[:k]

    def search(
        self,
        query_text: str,
        k: int = 8,
        recency_dedup: bool = False,
        as_of_version: Optional[int] = None,
    ) -> np.ndarray:
        pos, _ = self.search_with_scores(
            query_text=query_text,
            k=k,
            recency_dedup=recency_dedup,
            as_of_version=as_of_version,
        )
        return pos


class CRLEMv2HybridIndex:
    """
    Unified CRLEM-v2 v0.4.0 Dual-Channel Memory:
      - Semantic GPU channel: CRLEMv2SlabIndex (Exact 6-Probe E8 Gosset Lattice CSR Slabs)
      - Lexical sparse channel: CRLEMv2SparseChannel (Vectorized Okapi BM25)
      - Fusion: Parameter-free Deduplicated Balanced Interleaving with unified versioning.
    """

    def __init__(
        self,
        slab_index: CRLEMv2SlabIndex,
        sparse_channel: CRLEMv2SparseChannel,
        dedup_radius: int = 16,
    ):
        self.slab_index = slab_index
        self.sparse_channel = sparse_channel
        self.dedup_radius = int(dedup_radius)

    @property
    def current_version(self) -> int:
        return self.slab_index.current_version

    def supersede_by_token_positions(self, stale_positions: Iterable[int], radius: int = 24) -> int:
        pos_list = list(stale_positions)
        v1 = self.slab_index.supersede_by_token_positions(pos_list, radius=radius)
        self.sparse_channel.supersede_by_token_positions(pos_list, radius=radius)
        return v1

    def bytes_used(self) -> int:
        return self.slab_index.bytes_used() + self.sparse_channel.bytes_used()

    def search(
        self,
        query_unit_bands: torch.Tensor,
        query_text: str,
        k: int = 8,
        recency_dedup: bool = False,
        as_of_version: Optional[int] = None,
    ) -> np.ndarray:
        cand_k = max(k * 4, 32)
        dense_pos = self.slab_index.search(
            query_unit_bands,
            k=cand_k,
            recency_dedup=recency_dedup,
            as_of_version=as_of_version,
            sort_chronological=False,
        )
        sparse_pos = self.sparse_channel.search(
            query_text,
            k=cand_k,
            recency_dedup=recency_dedup,
            as_of_version=as_of_version,
        )
        return dedup_balanced_fuse(
            sparse_pos=sparse_pos,
            dense_pos=dense_pos,
            k=k,
            dedup_radius=self.dedup_radius,
        )
