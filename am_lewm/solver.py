"""Cross-entropy planning in an action manifold's latent space."""

import time
from typing import Any

import numpy as np
import torch

from stable_worldmodel.solver.cem import CEMSolver


class LatentCEMSolver(CEMSolver):
    """CEM solver that searches a compact latent and decodes full action plans."""

    def __init__(
        self,
        model: torch.nn.Module,
        manifold: torch.nn.Module,
        batch_size: int = 1,
        num_samples: int = 100,
        var_scale: float = 1,
        n_steps: int = 10,
        topk: int = 10,
        device: str | torch.device = "cuda",
        seed: int = 42,
        decoded_lower: torch.Tensor | None = None,
        decoded_upper: torch.Tensor | None = None,
    ) -> None:
        super().__init__(
            model=model,
            batch_size=batch_size,
            num_samples=num_samples,
            var_scale=var_scale,
            n_steps=n_steps,
            topk=topk,
            device=device,
            seed=seed,
        )
        if not 1 <= topk <= num_samples:
            raise ValueError("topk must be between 1 and num_samples")
        if batch_size <= 0 or n_steps <= 0:
            raise ValueError("batch_size and n_steps must be positive")
        if var_scale < 0:
            raise ValueError("var_scale must be non-negative")
        self.manifold = manifold
        if (decoded_lower is None) != (decoded_upper is None):
            raise ValueError("decoded lower and upper bounds must be provided together")
        if decoded_lower is not None:
            decoded_lower = torch.as_tensor(decoded_lower, dtype=self.dtype)
            decoded_upper = torch.as_tensor(decoded_upper, dtype=self.dtype)
            if decoded_lower.shape != decoded_upper.shape or not torch.all(decoded_lower < decoded_upper):
                raise ValueError("decoded bounds must have matching shape and lower < upper")
        self.decoded_lower = decoded_lower
        self.decoded_upper = decoded_upper
        self.solve_times: list[float] = []
        self.model_evaluations = 0

    def _validate_layout(self) -> None:
        action_shape = tuple(getattr(self.manifold, "action_shape", ()))
        if len(action_shape) != 2 or any(size <= 0 for size in action_shape):
            raise ValueError("manifold action_shape must contain two positive dimensions")
        if self.horizon != action_shape[0]:
            raise ValueError(
                f"solver horizon {self.horizon} does not match manifold horizon {action_shape[0]}"
            )
        if self.action_dim != action_shape[1]:
            raise ValueError(
                f"solver action_dim {self.action_dim} does not match manifold block width {action_shape[1]}"
            )
        if not isinstance(getattr(self.manifold, "latent_dim", None), int) or self.manifold.latent_dim <= 0:
            raise ValueError("manifold latent_dim must be a positive integer")

    @staticmethod
    def _slice(value: Any, start: int, end: int) -> Any:
        if torch.is_tensor(value) or isinstance(value, np.ndarray):
            return value[start:end]
        if isinstance(value, list):
            return value[start:end]
        return value

    def _sync(self) -> None:
        device = torch.device(self.device)
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)

    def _clamp_decoded(self, actions: torch.Tensor) -> torch.Tensor:
        if self.decoded_lower is None:
            return actions
        lower = self.decoded_lower.to(device=actions.device, dtype=actions.dtype)
        upper = self.decoded_upper.to(device=actions.device, dtype=actions.dtype)
        if lower.shape != actions.shape[-1:]:
            raise ValueError("decoded bounds do not match action block width")
        return actions.clamp(min=lower, max=upper)

    @torch.inference_mode()
    def solve(
        self, info_dict: dict, init_action: torch.Tensor | None = None
    ) -> dict:
        self._validate_layout()
        if init_action is not None and init_action.numel() != 0:
            raise ValueError("warm-start init_action is unsupported for a full horizon plan")
        if not info_dict:
            raise ValueError("info_dict must not be empty")

        first = next((v for v in info_dict.values() if hasattr(v, "__len__")), None)
        if first is None:
            raise ValueError("info_dict must contain a batched value")
        total_envs = len(first)
        latent_dim = self.manifold.latent_dim
        dtype = self.dtype
        device = torch.device(self.device)
        all_mean = torch.empty(total_envs, latent_dim, device=device, dtype=dtype)
        all_std = torch.empty_like(all_mean)
        expected_z = getattr(self.manifold, "z_dim", None)
        if not isinstance(expected_z, int) or expected_z <= 0:
            raise ValueError("manifold z_dim must be a positive integer")
        all_z0 = torch.empty(total_envs, expected_z, device=device, dtype=dtype)
        final_costs: list[float] = []

        self._sync()
        started = time.perf_counter()
        for start in range(0, total_envs, self.batch_size):
            end = min(start + self.batch_size, total_envs)
            current_bs = end - start
            batch_info = {
                key: self._slice(value, start, end) for key, value in info_dict.items()
            }
            for key, value in tuple(batch_info.items()):
                if torch.is_tensor(value):
                    target_dtype = dtype if value.is_floating_point() else value.dtype
                    batch_info[key] = value.to(device=device, dtype=target_dtype)

            # Environment history actions are raw 2D actions, while LeWM's
            # action encoder expects grouped 10D blocks. Encode pixels only.
            encoded = self.model.encode({'pixels': batch_info['pixels']})
            if "emb" not in encoded or encoded["emb"].ndim != 3:
                raise ValueError("model.encode must return emb with shape [B, T, D]")
            z0 = encoded["emb"][:, -1]
            if z0.shape != (current_bs, expected_z):
                raise ValueError(
                    f"encoded z0 must have shape ({current_bs}, {expected_z}), got {tuple(z0.shape)}"
                )

            batch_info['emb'] = encoded['emb']
            expanded_infos = {}
            for key, value in batch_info.items():
                if torch.is_tensor(value):
                    expanded_infos[key] = value.unsqueeze(1).expand(
                        current_bs, self.num_samples, *value.shape[1:]
                    )
                elif isinstance(value, np.ndarray):
                    expanded_infos[key] = np.repeat(value[:, None], self.num_samples, axis=1)
                else:
                    expanded_infos[key] = value

            mean = torch.zeros(current_bs, latent_dim, device=device, dtype=dtype)
            std = torch.full_like(mean, self.var_scale)
            elite_cost = None
            for _ in range(self.n_steps):
                candidates = torch.randn(
                    current_bs,
                    self.num_samples,
                    latent_dim,
                    generator=self.torch_gen,
                    device=device,
                    dtype=dtype,
                )
                candidates.mul_(std.unsqueeze(1)).add_(mean.unsqueeze(1))
                candidates[:, 0] = mean
                z_candidates = z0.unsqueeze(1).expand(-1, self.num_samples, -1)
                decoded = self.manifold.decode(z_candidates, candidates)
                decoded = self._clamp_decoded(decoded)
                expected_decoded = (
                    current_bs,
                    self.num_samples,
                    *self.manifold.action_shape,
                )
                if decoded.shape != expected_decoded:
                    raise ValueError(
                        f"manifold.decode must return {expected_decoded}, got {tuple(decoded.shape)}"
                    )
                costs = self.model.get_cost(expanded_infos, decoded)
                if not torch.is_tensor(costs) or costs.shape != (current_bs, self.num_samples):
                    raise ValueError(
                        f"model costs must have shape ({current_bs}, {self.num_samples})"
                    )
                elite_cost, elite_idx = torch.topk(
                    costs, self.topk, dim=1, largest=False
                )
                batch_idx = torch.arange(current_bs, device=device).unsqueeze(1)
                elites = candidates[batch_idx, elite_idx]
                mean = elites.mean(dim=1)
                std = elites.std(dim=1, unbiased=self.topk > 1)

            all_mean[start:end] = mean
            all_std[start:end] = std
            all_z0[start:end] = z0
            final_costs.extend(elite_cost.mean(dim=1).cpu().tolist())

        actions = self._clamp_decoded(self.manifold.decode(all_z0, all_mean))
        self._sync()
        elapsed = time.perf_counter() - started
        self.solve_times.append(elapsed)
        self.model_evaluations += total_envs * self.num_samples * self.horizon * self.n_steps
        return {
            "actions": actions.detach().cpu(),
            "costs": final_costs,
            "mean": [all_mean.detach().cpu()],
            "var": [all_std.detach().cpu()],
        }


__all__ = ["LatentCEMSolver"]
