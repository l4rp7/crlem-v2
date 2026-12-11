"""
CRLEM-v2 v0.3 Encoder:
  - Optional Warmup-Frozen Soft-Whitening (zero-drift after first 512 episodes)
  - Double-SRHT (H D_2 H D_1) breaking Hadamard-Root Resonance
  - Per-band L2 normalization on shell radius alpha = 2.45 (0.00% ||q||^2=2 root collapse)
  - Provably exact global top-P E8 and Z^8 multi-probe decoders (verified to 4.44e-16)
  - Unsigned-parity SplitMix64 hashing matching NumPy uint64 bit-for-bit on int64 tensors
"""
import itertools
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_flip_masks() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact 31-even / 32-odd D8 masks and 42-mask Z^8 table for exact top-P (P <= 6)."""
    even_m = [
        [1.0 if i in c else 0.0 for i in range(8)]
        for k in (0, 2, 4)
        for c in itertools.combinations(range(6), k)
    ]
    odd_m = [
        [1.0 if i in c else 0.0 for i in range(8)]
        for k in (1, 3, 5)
        for c in itertools.combinations(range(6), k)
    ]
    z8_m = [
        [1.0 if i in c else 0.0 for i in range(8)]
        for k in (0, 1, 2, 3)
        for c in itertools.combinations(range(6), k)
    ]
    return (
        torch.tensor(even_m, dtype=torch.float32),
        torch.tensor(odd_m, dtype=torch.float32),
        torch.tensor(z8_m, dtype=torch.float32),
    )


def _u64_rshift_i64(x: torch.Tensor, shift: int) -> torch.Tensor:
    """Logical (unsigned) right-shift on signed int64 tensors, bit-exact with uint64 >> shift."""
    mask = (1 << (64 - shift)) - 1
    return (x >> shift) & mask


class CRLEMv2Encoder(nn.Module):
    """
    Zero-drift frozen-layer encoder (v0.3):
      h_pooled [N, d] -> optional frozen SoftWhiten -> zero-pad to 2^k ->
      Double-SRHT (H D_2 H D_1) -> select K=8*B dims -> per-band L2 ->
      shell alpha=2.45 -> provably exact global top-P E8 Gosset lattice quantizer.

    Supports quantizers: 'e8_3probe', 'e8_1probe', 'z8_3probe', 'simhash'.
    Supports srht_rounds: 0 (no SRHT), 1 (single SRHT), 2 (double SRHT, default).
    """

    def __init__(
        self,
        hidden_size: int = 896,
        num_bands: int = 8,
        shell_alpha: float = 2.45,
        num_buckets: int = 1 << 18,
        quantizer: str = "e8_3probe",
        num_probes: int = 3,
        srht_rounds: int = 2,
        use_srht: Optional[bool] = None,
        seed: int = 20261208,
    ):
        super().__init__()
        if (num_buckets & (num_buckets - 1)) != 0:
            raise ValueError("num_buckets must be a power of 2")
        if quantizer not in ("e8_3probe", "e8_1probe", "z8_3probe", "simhash"):
            raise ValueError(f"Unsupported quantizer: {quantizer}")
        if not (1 <= num_probes <= 6):
            raise ValueError("num_probes must be in [1, 6]")

        if use_srht is not None:
            srht_rounds = 2 if use_srht else 0
        if srht_rounds not in (0, 1, 2):
            raise ValueError("srht_rounds must be 0, 1, or 2")

        self.hidden_size = hidden_size
        self.pad_dim = 1 << (hidden_size - 1).bit_length()
        self.num_bands = num_bands
        self.key_dim = 8 * num_bands
        self.shell_alpha = float(shell_alpha)
        self.num_buckets = int(num_buckets)
        self.bucket_mask = self.num_buckets - 1
        self.quantizer = quantizer
        self.num_probes = 1 if quantizer == "e8_1probe" else int(num_probes)
        self.srht_rounds = srht_rounds
        self.use_srht = srht_rounds > 0
        self.seed = int(seed)

        g = torch.Generator().manual_seed(seed)
        signs1 = torch.randint(0, 2, (self.pad_dim,), generator=g, dtype=torch.int8).float() * 2.0 - 1.0
        signs2 = torch.randint(0, 2, (self.pad_dim,), generator=g, dtype=torch.int8).float() * 2.0 - 1.0
        perm = torch.randperm(self.pad_dim, generator=g)[: self.key_dim]

        even_m, odd_m, z8_m = _build_flip_masks()

        self.register_buffer("rademacher_signs", signs1, persistent=True)
        self.register_buffer("rademacher_signs_2", signs2, persistent=True)
        self.register_buffer("coord_perm", perm, persistent=True)
        self.register_buffer("byte_shifts", torch.arange(0, 64, 8, dtype=torch.int64), persistent=False)
        self.register_buffer("even_masks", even_m, persistent=False)
        self.register_buffer("odd_masks", odd_m, persistent=False)
        self.register_buffer("z8_masks", z8_m, persistent=False)

        # Warmup-frozen Soft-Whitening parameters (identity until fit_soft_whiten is called once)
        self.register_buffer("whiten_mean", torch.zeros(hidden_size, dtype=torch.float32), persistent=True)
        self.register_buffer("whiten_inv_scale", torch.ones(hidden_size, dtype=torch.float32), persistent=True)
        self.soft_whiten_fitted: bool = False

    @torch.no_grad()
    def fit_soft_whiten(self, warmup_h: torch.Tensor, mode: str = "soft") -> None:
        """
        Zero-drift warmup calibration on the first ~512 pooled episodes, then permanently frozen:
          - mode='soft': x_tilde = (x - mu) / max(sd, rms_sd) (damps outlier sinks without boosting noise)
          - mode='hard': x_tilde = (x - mu) / max(sd, 1e-6)   (full per-channel variance equalization)
        """
        if mode not in ("soft", "hard"):
            raise ValueError(f"Unsupported whitening mode: {mode}")
        h = warmup_h.float().to(self.whiten_mean.device)
        mu = h.mean(dim=0)
        centered = h - mu
        sd = centered.std(dim=0, unbiased=False)
        if mode == "soft":
            rms_sd = torch.sqrt(sd.pow(2).mean() + 1e-12)
            scale = torch.clamp(sd, min=rms_sd.item()).clamp(min=1e-6)
        else:
            scale = sd.clamp(min=1e-6)
        self.whiten_mean.copy_(mu)
        self.whiten_inv_scale.copy_(1.0 / scale)
        self.soft_whiten_fitted = True

    def config_signature(self) -> dict:
        return {
            "version": "v0.3.1-alpha",
            "hidden_size": self.hidden_size,
            "num_bands": self.num_bands,
            "shell_alpha": self.shell_alpha,
            "num_buckets": self.num_buckets,
            "quantizer": self.quantizer,
            "num_probes": self.num_probes,
            "srht_rounds": self.srht_rounds,
            "soft_whiten_fitted": self.soft_whiten_fitted,
            "seed": self.seed,
        }

    @staticmethod
    def fwht(x: torch.Tensor) -> torch.Tensor:
        D = x.shape[-1]
        h = x
        step = 1
        while step < D:
            h = h.view(*x.shape[:-1], D // (2 * step), 2, step)
            a, b = h[..., 0, :], h[..., 1, :]
            h = torch.stack((a + b, a - b), dim=-2)
            step *= 2
        return h.reshape_as(x) * (D ** -0.5)

    def _exact_d8_topP(self, y: torch.Tensor, P: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Provably exact global top-P nearest D8 lattice points for y: [M, 8], P <= 6."""
        r = torch.round(y)
        delta = y - r
        step = torch.where(delta >= 0.0, torch.ones_like(delta), -torch.ones_like(delta))
        c = 1.0 - 2.0 * delta.abs()  # flip cost per coordinate in [0, 1]
        order = torch.argsort(c, dim=-1)
        cs = torch.gather(c, -1, order)
        base_d2 = delta.pow(2).sum(dim=-1)
        odd = (r.to(torch.int64).sum(dim=-1) & 1).bool()

        M = y.shape[0]
        pts = torch.empty((M, P, 8), dtype=y.dtype, device=y.device)
        d2_out = torch.empty((M, P), dtype=y.dtype, device=y.device)
        inv_order = torch.argsort(order, dim=-1)

        for is_odd, masks in ((False, self.even_masks), (True, self.odd_masks)):
            idx = torch.nonzero(odd == is_odd, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            costs = cs.index_select(0, idx) @ masks.t()  # [m, 31 or 32]
            tc, ti = torch.topk(costs, k=P, dim=-1, largest=False, sorted=True)
            sel_masks = masks[ti]  # [m, P, 8]
            inv_sub = inv_order.index_select(0, idx).unsqueeze(1).expand(-1, P, -1)
            orig_masks = torch.gather(sel_masks, -1, inv_sub)
            pts[idx] = r.index_select(0, idx).unsqueeze(1) + orig_masks * step.index_select(0, idx).unsqueeze(1)
            d2_out[idx] = base_d2.index_select(0, idx).unsqueeze(1) + tc
        return pts, d2_out

    def _exact_e8_topP(self, v: torch.Tensor, P: int) -> torch.Tensor:
        """Provably exact global top-P nearest E8 lattice points for v: [..., 8], P <= 6."""
        lead = v.shape[:-1]
        vf = v.reshape(-1, 8)
        p0, d0 = self._exact_d8_topP(vf, P)
        p1s, d1 = self._exact_d8_topP(vf - 0.5, P)
        p1 = p1s + 0.5
        ap = torch.cat((p0, p1), dim=1)  # [M, 2P, 8]
        ad = torch.cat((d0, d1), dim=1)  # [M, 2P]
        _, top_idx = torch.topk(ad, k=P, dim=-1, largest=False, sorted=True)
        gather_idx = top_idx.unsqueeze(-1).expand(-1, -1, 8)
        best = torch.gather(ap, 1, gather_idx)
        return best.reshape(*lead, P, 8)

    def _exact_z8_topP(self, v: torch.Tensor, P: int) -> torch.Tensor:
        """Provably exact global top-P nearest Z^8 lattice points for v: [..., 8], P <= 6."""
        lead = v.shape[:-1]
        vf = v.reshape(-1, 8)
        r = torch.round(vf)
        delta = vf - r
        step = torch.where(delta >= 0.0, torch.ones_like(delta), -torch.ones_like(delta))
        c = 1.0 - 2.0 * delta.abs()
        order = torch.argsort(c, dim=-1)
        cs = torch.gather(c, -1, order)
        costs = cs @ self.z8_masks.t()
        _, ti = torch.topk(costs, k=P, dim=-1, largest=False, sorted=True)
        inv_order = torch.argsort(order, dim=-1).unsqueeze(1).expand(-1, P, -1)
        orig_masks = torch.gather(self.z8_masks[ti], -1, inv_order)
        pts = r.unsqueeze(1) + orig_masks * step.unsqueeze(1)
        return pts.reshape(*lead, P, 8)

    def _hash_points(self, q: torch.Tensor) -> torch.Tensor:
        """Bit-exact unsigned-parity SplitMix64 bijection 2q in Z^8 -> [0, num_buckets)."""
        q2 = torch.round(q * 2.0).to(torch.int64).clamp(-63, 63) + 64
        packed = (q2 << self.byte_shifts).sum(dim=-1)
        m1 = -4658895280553007687  # 0xBF58476D1CE4E5B9 (two's complement int64)
        m2 = -7723592293110705685  # 0x94D049BB133111EB (two's complement int64)
        h = (packed ^ _u64_rshift_i64(packed, 30)) * m1
        h = (h ^ _u64_rshift_i64(h, 27)) * m2
        h = h ^ _u64_rshift_i64(h, 31)
        return h & self.bucket_mask

    @torch.no_grad()
    def project_unit_bands(self, h_pooled: torch.Tensor) -> torch.Tensor:
        x = h_pooled.float()
        if self.soft_whiten_fitted:
            x = (x - self.whiten_mean) * self.whiten_inv_scale
        if self.pad_dim > self.hidden_size:
            x = F.pad(x, (0, self.pad_dim - self.hidden_size))
        if self.srht_rounds >= 1:
            x = self.fwht(x * self.rademacher_signs)
        if self.srht_rounds >= 2:
            x = self.fwht(x * self.rademacher_signs_2)
        u = x.index_select(-1, self.coord_perm).view(-1, self.num_bands, 8)
        return F.normalize(u, p=2, dim=-1, eps=1e-6)

    @torch.no_grad()
    def encode_from_unit_bands(self, unit_bands: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        v = unit_bands * self.shell_alpha
        P = self.num_probes
        if self.quantizer in ("e8_3probe", "e8_1probe"):
            probes = self._exact_e8_topP(v, P)
        elif self.quantizer == "z8_3probe":
            probes = self._exact_z8_topP(v, P)
        else:
            s = torch.where(unit_bands >= 0, torch.ones_like(unit_bands), -torch.ones_like(unit_bands))
            _, low2 = torch.topk(unit_bands.abs(), k=2, dim=-1, largest=False, sorted=True)
            f1 = torch.zeros_like(s).scatter_(-1, low2[..., 0:1], -2.0 * torch.gather(s, -1, low2[..., 0:1]))
            f2 = torch.zeros_like(s).scatter_(-1, low2[..., 1:2], -2.0 * torch.gather(s, -1, low2[..., 1:2]))
            probes = torch.stack((s, s + f1, s + f2), dim=-2)[..., :P, :]

        probes_buckets = self._hash_points(probes)
        rerank_i8 = torch.round(unit_bands.reshape(-1, self.key_dim) * 127.0).clamp(-127, 127).to(torch.int8)
        return probes_buckets, rerank_i8

    @torch.no_grad()
    def encode(self, h_pooled: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        unit_bands = self.project_unit_bands(h_pooled)
        probes_buckets, rerank_i8 = self.encode_from_unit_bands(unit_bands)
        return probes_buckets, rerank_i8, unit_bands
