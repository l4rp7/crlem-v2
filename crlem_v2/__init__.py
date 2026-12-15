"""CRLEM-v2 v0.4.0: Exact E8 Gosset Lattice + Dual-Channel Append-Only Versioned Memory."""
from .encoder import CRLEMv2Encoder
from .hybrid_index import CRLEMv2HybridIndex, CRLEMv2SparseChannel, dedup_balanced_fuse, tokenize_alnum
from .qwen_hook import EarlyExitLayerExtractor, rms_mean_pool
from .semantic_backbone import DEFAULT_SEMANTIC_MODEL_ID, RetrievalAlignedBackbone
from .slab_index import CRLEMv2SlabIndex, SlabSnapshot

__all__ = [
    "CRLEMv2Encoder",
    "CRLEMv2SlabIndex",
    "CRLEMv2SparseChannel",
    "CRLEMv2HybridIndex",
    "RetrievalAlignedBackbone",
    "DEFAULT_SEMANTIC_MODEL_ID",
    "SlabSnapshot",
    "EarlyExitLayerExtractor",
    "rms_mean_pool",
    "dedup_balanced_fuse",
    "tokenize_alnum",
]
__version__ = "0.4.0"
