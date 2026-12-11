"""CRLEM-v2: Closed-Form 3-Probe E8 Lattice Episodic Memory."""
from .encoder import CRLEMv2Encoder
from .slab_index import CRLEMv2SlabIndex, SlabSnapshot
from .qwen_hook import EarlyExitLayerExtractor, rms_mean_pool

__all__ = [
    "CRLEMv2Encoder",
    "CRLEMv2SlabIndex",
    "SlabSnapshot",
    "EarlyExitLayerExtractor",
    "rms_mean_pool",
]
__version__ = "0.3.1a0"
