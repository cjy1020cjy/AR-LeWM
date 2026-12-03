"""Bounded action-manifold components for a frozen LeWM backbone."""

from math import prod
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    )


class ActionManifold(nn.Module):
    """VAE action manifold aligned to the change between two LeWM latents."""

    def __init__(
        self,
        latent_dim: int = 4,
        z_dim: int = 192,
        action_shape: Sequence[int] = (5, 10),
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        if latent_dim <= 0 or z_dim <= 0 or hidden_dim <= 0:
            raise ValueError("model dimensions must be positive")
        if not action_shape or any(size <= 0 for size in action_shape):
            raise ValueError("action_shape dimensions must be positive")

        self.latent_dim = latent_dim
        self.z_dim = z_dim
        self.action_shape: Tuple[int, ...] = tuple(action_shape)
        self.action_dim = prod(self.action_shape)
        self.action_encoder = _mlp(self.action_dim, hidden_dim, 2 * latent_dim)
        self.change_encoder = _mlp(2 * z_dim, hidden_dim, latent_dim)
        self.action_decoder = _mlp(z_dim + latent_dim, hidden_dim, self.action_dim)
        self.register_buffer("z_mean", torch.zeros(z_dim))
        self.register_buffer("z_std", torch.ones(z_dim))

    def set_z_normalization(self, mean: Tensor, std: Tensor) -> None:
        """Set externally estimated per-dimension latent statistics."""
        if mean.shape != (self.z_dim,) or std.shape != (self.z_dim,):
            raise ValueError(f"mean and std must both have shape ({self.z_dim},)")
        if torch.any(std <= 0):
            raise ValueError("z standard deviations must be positive")
        self.z_mean.copy_(mean.to(device=self.z_mean.device, dtype=self.z_mean.dtype))
        self.z_std.copy_(std.to(device=self.z_std.device, dtype=self.z_std.dtype))

    def _normalize_z(self, z: Tensor) -> Tensor:
        if z.shape[-1] != self.z_dim:
            raise ValueError(f"expected final z dimension {self.z_dim}, got {z.shape[-1]}")
        return (z - self.z_mean) / self.z_std

    def encode_actions(self, actions: Tensor) -> Tuple[Tensor, Tensor]:
        if tuple(actions.shape[-len(self.action_shape) :]) != self.action_shape:
            raise ValueError(f"expected trailing action shape {self.action_shape}")
        params = self.action_encoder(actions.flatten(start_dim=-len(self.action_shape)))
        return params.chunk(2, dim=-1)

    def encode_change(self, z0: Tensor, zend: Tensor) -> Tensor:
        if z0.shape != zend.shape:
            raise ValueError("z0 and zend must have identical shapes")
        return self.change_encoder(torch.cat((self._normalize_z(z0), self._normalize_z(zend)), dim=-1))

    def decode(self, z0: Tensor, latent: Tensor) -> Tensor:
        if z0.shape[:-1] != latent.shape[:-1] or latent.shape[-1] != self.latent_dim:
            raise ValueError("z0 and latent leading shapes must match")
        flat = self.action_decoder(torch.cat((self._normalize_z(z0), latent), dim=-1))
        return flat.reshape(*flat.shape[:-1], *self.action_shape)

    def forward(self, z0: Tensor, actions: Tensor, sample: bool = True) -> Dict[str, Tensor]:
        mu, logvar = self.encode_actions(actions)
        latent = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if sample else mu
        return {
            "reconstruction": self.decode(z0, latent),
            "mu": mu,
            "logvar": logvar,
            "latent": latent,
        }

    @staticmethod
    def loss(
        output: Dict[str, Tensor],
        actions: Tensor,
        change_latent: Tensor,
        beta: float = 1.0,
        align_weight: float = 1.0,
    ) -> Dict[str, Tensor]:
        reconstruction = F.l1_loss(output["reconstruction"], actions)
        mu, logvar = output["mu"], output["logvar"]
        kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).mean()
        alignment = (1 - F.cosine_similarity(mu, change_latent, dim=-1, eps=1e-8)).mean()
        reduce_dims = tuple(range(mu.ndim - 1))
        latent_variance = mu.var(dim=reduce_dims, unbiased=False)
        return {
            "loss": reconstruction + beta * kl + align_weight * alignment,
            "reconstruction": reconstruction,
            "kl": kl,
            "alignment": alignment,
            "latent_variance": latent_variance,
        }


def freeze_module(module: nn.Module) -> nn.Module:
    """Freeze parameters and running statistics while retaining input gradients."""
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


def frozen_rollout(
    model: nn.Module,
    z_history: Tensor,
    actions: Tensor,
    history_actions: Optional[Tensor] = None,
) -> Tensor:
    """Differentiably roll five future action blocks through a frozen LeWM.

    ``z_history`` is ``[B,H,D]`` and ``history_actions`` contains the ``H-1``
    action blocks connecting those cached states. The predictor context is
    truncated to the most recent three states at every step.
    """
    if z_history.ndim != 3 or actions.ndim < 3:
        raise ValueError("z_history must be [B,H,D] and actions must be [B,5,...]")
    if actions.shape[0] != z_history.shape[0] or actions.shape[1] != 5:
        raise ValueError("actions must have shape [B,5,...] with the same batch size")
    history_len = z_history.shape[1]
    expected_past = history_len - 1
    if history_actions is None:
        if expected_past:
            raise ValueError("history_actions must contain H - 1 action blocks")
        all_actions = actions
    else:
        if history_actions.shape[:2] != (z_history.shape[0], expected_past):
            raise ValueError("history_actions must contain H - 1 action blocks")
        if history_actions.shape[2:] != actions.shape[2:]:
            raise ValueError("past and future action block shapes must match")
        all_actions = torch.cat((history_actions, actions), dim=1)

    all_action_embeddings = model.action_encoder(all_actions)
    states = list(z_history.unbind(dim=1))
    futures = []
    for step in range(5):
        context_start = max(0, len(states) - 3)
        state_context = torch.stack(states[context_start:], dim=1)
        transition_end = expected_past + step + 1
        action_context = all_action_embeddings[:, context_start:transition_end]
        prediction = model.predict(state_context, action_context)
        next_state = prediction[:, -1]
        states.append(next_state)
        futures.append(next_state)
    return torch.stack(futures, dim=1)


__all__ = ["ActionManifold", "freeze_module", "frozen_rollout"]
