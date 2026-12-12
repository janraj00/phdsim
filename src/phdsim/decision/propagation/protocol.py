"""Protocol for cross-modal label/belief propagators operating on rover reference anchors."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol, runtime_checkable

from phdsim.belief.semantic_terrain import Grid, Prediction
from phdsim.decision.types import AgentMapState, ReferenceAnchor


@runtime_checkable
class CrossModalPropagator(Protocol):
    """Extract reference anchors from rover observations and propagate locally at receivers."""

    propagate_to_peers: bool

    def extract_anchors(
        self,
        sender_id: str,
        cell_indices: Iterable[int],
        rgb_features: tuple[tuple[float, float, float] | None, ...],
        rgb_preds: tuple[Prediction | None, ...],
        lidar_preds: tuple[Prediction | None, ...],
        fused_preds: tuple[Prediction | None, ...],
        grid: Grid,
    ) -> list[ReferenceAnchor]:
        ...

    def propagate(
        self,
        classes: tuple[str, ...],
        grid: Grid,
        rgb_features: tuple[tuple[float, float, float] | None, ...],
        rgb_preds: tuple[Prediction | None, ...],
        lidar_preds: tuple[Prediction | None, ...],
        fused_preds: tuple[Prediction | None, ...],
        anchors: tuple[ReferenceAnchor, ...],
    ) -> tuple[tuple[Prediction | None, ...], frozenset[int], dict[str, int]]:
        ...

    def expected_influence(
        self,
        seed_indices: Iterable[int],
        state: AgentMapState,
    ) -> dict[int, float]:
        """Return expected downstream influence weights w_j in (0, 1] for unvisited cells outside seed_indices."""
        ...
