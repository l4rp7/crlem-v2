"""
CRLEM-v2 v0.3 GPU/CPU Contiguous CSR Posting-List Slab Index with Real Append-Only Versioning.

Memory footprint (exact):
  - Postings:          8 bands * 4 B =  32 B / episode
  - int8 rerank keys: 64 dims  * 1 B =  64 B / episode
  - Token positions:              4 B =   4 B / episode
  - Version metadata (created + superseded): 8 B / episode
  ---------------------------------------------------------
  Marginal total:                      108 B / episode
  Fixed CSR offsets: B * (M + 1) * 4 B (= 8.00 MiB for B=8, M=2^18; 2.00 MiB for M=2^16)
"""
from dataclasses import dataclass
from typing import Iterable, Optional
import numpy as np
import torch
from .encoder import CRLEMv2Encoder


@dataclass
class SlabSnapshot:
    version: int
    offsets: torch.Tensor   # [B, M + 1] int32
    postings: torch.Tensor  # [B, N] int32


class CRLEMv2SlabIndex:
    def __init__(
        self,
        encoder: CRLEMv2Encoder,
        probe_cap: int = 48,
        device: Optional[str] = None,
    ):
        self.encoder = encoder
        self.B = encoder.num_bands
        self.M = encoder.num_buckets
        self.K = encoder.key_dim
        self.probe_cap = int(probe_cap)
        self.device = torch.device(device) if device is not None else encoder.rademacher_signs.device
        self.slab: Optional[SlabSnapshot] = None
        self.rerank_keys_i8: Optional[torch.Tensor] = None
        self.token_pos: Optional[torch.Tensor] = None
        self.version_created: Optional[torch.Tensor] = None
        self.version_superseded: Optional[torch.Tensor] = None
        self.current_version = 0

    @torch.no_grad()
    def build_from_unit_bands(self, unit_bands_np: np.ndarray, token_pos_np: np.ndarray) -> None:
        N = int(unit_bands_np.shape[0])
        self.current_version = 1
        primary_buckets = torch.empty((N, self.B), dtype=torch.int32, device=self.device)
        rerank_i8 = torch.empty((N, self.K), dtype=torch.int8, device=self.device)
        bs = 32_768
        for s in range(0, N, bs):
            e = min(N, s + bs)
            ub = torch.from_numpy(np.asarray(unit_bands_np[s:e], dtype=np.float32)).to(self.device)
            pb, r8 = self.encoder.encode_from_unit_bands(ub)
            primary_buckets[s:e] = pb[:, :, 0].to(torch.int32)
            rerank_i8[s:e] = r8

        offsets = torch.zeros((self.B, self.M + 1), dtype=torch.int32, device=self.device)
        postings = torch.empty((self.B, N), dtype=torch.int32, device=self.device)
        ep_ids = torch.arange(N, dtype=torch.int32, device=self.device)
        for b in range(self.B):
            sorted_b, perm = torch.sort(primary_buckets[:, b])
            postings[b] = ep_ids.index_select(0, perm)
            counts = torch.bincount(sorted_b.long(), minlength=self.M).to(torch.int32)
            offsets[b, 1:] = torch.cumsum(counts, dim=0)
        del primary_buckets
        self.slab = SlabSnapshot(version=1, offsets=offsets, postings=postings)
        self.rerank_keys_i8 = rerank_i8
        self.token_pos = torch.from_numpy(token_pos_np.astype(np.int32)).to(self.device)
        self.version_created = torch.ones(N, dtype=torch.int32, device=self.device)
        self.version_superseded = torch.full((N,), 0x7FFFFFFF, dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def supersede_episodes(self, ep_ids: Iterable[int]) -> int:
        """
        Append-only state mutation: marks stale episode IDs superseded at a new monotonic version.
        Historical snapshots at version < new_version continue to see old records deterministically.
        """
        if self.slab is None:
            raise RuntimeError("Index is not built")
        ids = list(ep_ids)
        if not ids:
            return self.current_version
        self.current_version += 1
        idx_t = torch.tensor(ids, dtype=torch.long, device=self.device)
        cur = self.version_superseded[idx_t]
        self.version_superseded[idx_t] = torch.minimum(
            cur, torch.full_like(cur, self.current_version)
        )
        return self.current_version

    @torch.no_grad()
    def supersede_by_token_positions(self, stale_positions: Iterable[int], radius: int = 24) -> int:
        """Marks all episodes whose token_pos falls within +/- radius of any stale position."""
        if self.token_pos is None:
            raise RuntimeError("Index is not built")
        tp_np = self.token_pos.cpu().numpy()
        stale_ids = []
        for pos in stale_positions:
            lo = int(np.searchsorted(tp_np, pos - radius, side="left"))
            hi = int(np.searchsorted(tp_np, pos + radius, side="right"))
            if hi > lo:
                stale_ids.extend(range(lo, hi))
        return self.supersede_episodes(sorted(set(stale_ids)))

    def bytes_used(self) -> int:
        if self.slab is None:
            return 0
        return int(
            self.slab.offsets.numel() * 4
            + self.slab.postings.numel() * 4
            + self.rerank_keys_i8.numel() * 1
            + self.token_pos.numel() * 4
            + self.version_created.numel() * 4
            + self.version_superseded.numel() * 4
        )

    @torch.no_grad()
    def search(
        self,
        query_unit_bands: torch.Tensor,
        k: int = 8,
        recency_dedup: bool = False,
        as_of_version: Optional[int] = None,
        sort_chronological: bool = False,
    ) -> np.ndarray:
        """
        Returns top-k token positions ranked by relevance score (highest first by default)
        so multi-hop variable tracking inspects the top-scoring spans first.
        Set sort_chronological=True only when chronological ordering is explicitly desired.
        """
        probes_buckets, q_rerank_i8 = self.encoder.encode_from_unit_bands(query_unit_bands)
        pb = probes_buckets[0]
        q_r8 = q_rerank_i8[0].float()
        B, P = pb.shape
        C = self.probe_cap
        band_idx = torch.arange(B, device=self.device)[:, None].expand(B, P)
        starts = self.slab.offsets[band_idx, pb]
        ends = self.slab.offsets[band_idx, pb + 1]
        lens = (ends - starts).clamp(max=C)
        offsets_grid = torch.arange(C, dtype=torch.int32, device=self.device)[None, None, :]
        valid = offsets_grid < lens.unsqueeze(-1)
        max_pos = max(0, self.slab.postings.shape[1] - 1)
        gather_pos = (starts.unsqueeze(-1) + offsets_grid).clamp(max=max_pos)
        gathered = self.slab.postings[band_idx.unsqueeze(-1), gather_pos.long()]
        cands = torch.unique(gathered[valid])
        if cands.numel() == 0:
            return np.array([], dtype=np.int32)

        ver = self.current_version if as_of_version is None else int(as_of_version)
        alive = (self.version_created[cands.long()] <= ver) & (
            self.version_superseded[cands.long()] > ver
        )
        cands = cands[alive]
        if cands.numel() == 0:
            return np.array([], dtype=np.int32)

        cand_keys = self.rerank_keys_i8[cands.long()].float()
        scores = (cand_keys @ q_r8) / (127.0 * 127.0 * B)
        fetch_k = min(k * 4 if recency_dedup else k, cands.numel())
        top_vals, top_idx = torch.topk(scores, k=fetch_k, largest=True, sorted=True)
        pos = self.token_pos[cands[top_idx].long()].cpu().numpy()
        if recency_dedup and len(pos) > k:
            s_np = top_vals.cpu().numpy()
            order = np.lexsort((-pos, -np.round(s_np / 0.025)))
            pos = pos[order[:k]]
        return np.sort(pos) if sort_chronological else pos[:k]
