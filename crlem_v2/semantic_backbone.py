"""Lightweight retrieval-aligned semantic backbone (BAAI/bge-small-en-v1.5, 33M params, 384D).

Replaces frozen causal-decoder intermediate layer pooling after empirical T4 verification
proved that frozen Qwen2.5-0.5B layer-15 hidden states cap even exact brute-force FP32
FAISS FlatIP at 5.92% Recall@8 at 10M tokens due to query-to-document cosine misalignment.
"""
from typing import List
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

DEFAULT_SEMANTIC_MODEL_ID = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class RetrievalAlignedBackbone:
    """33M-parameter FP16 retrieval-aligned bi-encoder (~65 MB VRAM)."""

    def __init__(
        self,
        model_id: str = DEFAULT_SEMANTIC_MODEL_ID,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        self.model_id = model_id
        self.device = device
        self.dtype = dtype if device.startswith("cuda") else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_id)
        try:
            self.enc = AutoModel.from_pretrained(model_id, dtype=self.dtype).to(device).eval()
        except TypeError:
            self.enc = AutoModel.from_pretrained(model_id, torch_dtype=self.dtype).to(device).eval()
        for p in self.enc.parameters():
            p.requires_grad_(False)
        self.hidden_size = int(self.enc.config.hidden_size)

    @torch.no_grad()
    def encode_texts(
        self,
        texts: List[str],
        batch_size: int = 512,
        max_length: int = 64,
        is_query: bool = False,
    ) -> np.ndarray:
        """Returns L2-normalized FP32 embeddings [N, hidden_size]."""
        if is_query:
            texts = [BGE_QUERY_PREFIX + t for t in texts]
        out_chunks: List[np.ndarray] = []
        for s in range(0, len(texts), batch_size):
            batch = texts[s : s + batch_size]
            inp = self.tok(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(self.device)
            cls_h = self.enc(**inp).last_hidden_state[:, 0]
            normed = F.normalize(cls_h.float(), p=2, dim=-1)
            out_chunks.append(normed.cpu().numpy().astype(np.float32))
        return np.concatenate(out_chunks, axis=0) if out_chunks else np.empty((0, self.hidden_size), dtype=np.float32)

    @torch.no_grad()
    def encode_query_tensor(self, query_text: str, max_length: int = 64) -> torch.Tensor:
        """Fast single-query GPU tensor encoding [1, hidden_size] (FP32)."""
        inp = self.tok(
            [BGE_QUERY_PREFIX + query_text],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(self.device)
        cls_h = self.enc(**inp).last_hidden_state[:, 0]
        return F.normalize(cls_h.float(), p=2, dim=-1)
