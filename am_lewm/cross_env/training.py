"""Shape and provenance guards shared by cross-environment AM training."""

from __future__ import annotations

from typing import Mapping, Sequence

import torch


def parse_action_shape(value: str | Sequence[int]) -> tuple[int, ...]:
    if isinstance(value, str):
        try:
            shape = tuple(int(part.strip()) for part in value.split(","))
        except ValueError as exc:
            raise ValueError("action shape must be comma-separated integers") from exc
    else:
        shape = tuple(int(part) for part in value)
    if len(shape) != 2 or any(part <= 0 for part in shape):
        raise ValueError("action shape must contain two positive dimensions")
    return shape


def validate_training_cache(
    cache: Mapping[str, object],
    *,
    environment: str,
    action_shape: Sequence[int],
    z_dim: int,
    official_sha256: str,
) -> None:
    required = {"actions", "z", "official_sha256", "environment"}
    missing = sorted(required.difference(cache))
    if missing:
        raise ValueError(f"training cache missing keys: {', '.join(missing)}")
    actions = cache["actions"]
    z = cache["z"]
    if not torch.is_tensor(actions) or not torch.is_tensor(z):
        raise ValueError("training cache actions and z must be tensors")
    expected_shape = parse_action_shape(action_shape)
    if tuple(actions.shape[1:]) != expected_shape:
        raise ValueError(
            f"action shape mismatch: expected {expected_shape}, got {tuple(actions.shape[1:])}"
        )
    if z.ndim != 3 or z.shape[0] != actions.shape[0] or z.shape[-1] != z_dim:
        raise ValueError(
            f"latent shape mismatch: expected [N,T,{z_dim}] paired with actions, got {tuple(z.shape)}"
        )
    if cache["environment"] != environment:
        raise ValueError(
            f"cache environment mismatch: expected {environment}, got {cache['environment']}"
        )
    if cache["official_sha256"] != official_sha256:
        raise ValueError("official model digest mismatch in training cache")


def checkpoint_metadata(
    *,
    environment: str,
    action_shape: Sequence[int],
    latent_dim: int,
    z_dim: int,
    official_sha256: str,
    cache_sha256: str,
) -> dict[str, object]:
    if latent_dim <= 0 or z_dim <= 0:
        raise ValueError("latent dimensions must be positive")
    if not official_sha256 or not cache_sha256:
        raise ValueError("source digests must be non-empty")
    return {
        "environment": environment,
        "action_shape": list(parse_action_shape(action_shape)),
        "latent_dim": int(latent_dim),
        "z_dim": int(z_dim),
        "official_sha256": official_sha256,
        "cache_sha256": cache_sha256,
    }


def validate_checkpoint_metadata(
    checkpoint: Mapping[str, object],
    *,
    environment: str,
    action_shape: Sequence[int],
    official_sha256: str,
) -> None:
    metadata = checkpoint.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("checkpoint metadata is missing")
    if metadata.get("environment") != environment:
        raise ValueError("checkpoint environment mismatch")
    if tuple(metadata.get("action_shape", ())) != parse_action_shape(action_shape):
        raise ValueError("checkpoint action shape mismatch")
    if metadata.get("official_sha256") != official_sha256:
        raise ValueError("checkpoint official model digest mismatch")
