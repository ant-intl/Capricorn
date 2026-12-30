"""Shared native DeepSeek routing for inference and fidelity measurements."""

import math
from typing import Iterator

import torch


def assignments_by_expert(
    flat_experts: torch.Tensor,
    flat_weights: torch.Tensor,
    capacity: int,
) -> Iterator[tuple[int, torch.Tensor]]:
    """Yield expert IDs and retained indices into the token-major selection."""
    # Subtracting scores from expert IDs can give adjacent experts identical
    # FP32 keys when scores approach zero or one.
    grouped = torch.sort(flat_experts, stable=True).indices
    counts = flat_experts.bincount().tolist()
    for expert, positions in enumerate(grouped.split(counts)):
        if not positions.numel():
            continue
        if positions.numel() > capacity:
            # Both sorts are stable, so equal scores favor earlier tokens.
            order = torch.sort(
                flat_weights[positions], descending=True, stable=True
            ).indices
            positions = positions[order[:capacity]]
        yield expert, positions


def assignment_from_selection(
    selected_experts: torch.Tensor,
    selected_weights: torch.Tensor,
    *,
    num_experts: int,
    capacity_top_k: int,
    capacity_factor: float,
) -> torch.Tensor:
    if selected_experts.ndim != 2:
        raise ValueError("selected experts must have shape [tokens, top_k]")
    if selected_weights.shape != selected_experts.shape:
        raise ValueError("selected expert indices and weights must align")
    num_tokens, active_top_k = selected_experts.shape
    if not 1 <= active_top_k <= num_experts:
        raise ValueError(
            f"active_top_k must be in [1, {num_experts}], "
            f"got {active_top_k}"
        )
    capacity = math.ceil(
        num_tokens * capacity_top_k * capacity_factor / num_experts
    )

    assignment = torch.zeros(
        (num_tokens, num_experts),
        dtype=torch.bool,
        device=selected_experts.device,
    )
    for expert, positions in assignments_by_expert(
        selected_experts.reshape(-1), selected_weights.reshape(-1), capacity
    ):
        tokens = torch.div(positions, active_top_k, rounding_mode="floor")
        assignment[tokens, expert] = True
    return assignment
