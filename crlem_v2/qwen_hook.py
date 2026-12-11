"""Transformers-agnostic early-exit forward hook for frozen layer 2L/3 extraction."""
from typing import Optional
import torch


class _EarlyExitLayer2L3(Exception):
    """Control-flow exception halting forward pass immediately after hook_layer_idx."""


def rms_mean_pool(h: torch.Tensor) -> torch.Tensor:
    rms = torch.rsqrt(h.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return (h.float() * rms).mean(dim=-2)


class EarlyExitLayerExtractor:
    """
    Uses model.model(input_ids=..., use_cache=False) so transformers constructs
    exact native causal masks and RoPE across all versions (4.44-4.55+), while
    aborting immediately after layer 2L/3 to skip upper layers and lm_head.
    """

    def __init__(self, model, hook_layer_idx: Optional[int] = None):
        self.model = model
        L = model.config.num_hidden_layers
        self.hook_layer_idx = ((2 * L) // 3 - 1) if hook_layer_idx is None else hook_layer_idx
        self._captured: Optional[torch.Tensor] = None

    @torch.no_grad()
    def extract(self, input_ids: torch.Tensor) -> torch.Tensor:
        self._captured = None

        def _hook(_mod, _inp, out):
            self._captured = out[0] if isinstance(out, tuple) else out
            raise _EarlyExitLayer2L3()

        handle = self.model.model.layers[self.hook_layer_idx].register_forward_hook(_hook)
        try:
            self.model.model(input_ids=input_ids, use_cache=False)
        except _EarlyExitLayer2L3:
            pass
        finally:
            handle.remove()

        if self._captured is None:
            raise RuntimeError(f"Failed to capture hidden state at layer {self.hook_layer_idx}")
        return self._captured
