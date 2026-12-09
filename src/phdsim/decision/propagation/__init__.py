"""Plug-in cross-modal propagators for transferring confirmed rover evidence to unvisited RGB cells."""

from __future__ import annotations

from typing import Any

from phdsim.decision.propagation.propagators import GatedPropagator, NaivePropagator, NonePropagator
from phdsim.decision.propagation.protocol import CrossModalPropagator


PROPAGATION_TYPES: tuple[str, ...] = ("none", "naive", "gated")


def build_propagator(prop_type: str, params: dict[str, Any]) -> CrossModalPropagator:
    if prop_type == "none":
        if params:
            raise ValueError(f"none propagation does not accept parameters: {sorted(params)}")
        return NonePropagator()
    if prop_type == "naive":
        unknown = set(params) - {
            "rgb_radius", "rgb_sigma", "blend_alpha", "propagate_to_peers", "dedup_rgb_radius",
        }
        if unknown:
            raise ValueError(f"unknown naive propagation parameters: {sorted(unknown)}")
        return NaivePropagator(
            rgb_radius=float(params.get("rgb_radius", 0.12)),
            rgb_sigma=float(params.get("rgb_sigma", 0.05)),
            blend_alpha=float(params.get("blend_alpha", 0.9)),
            propagate_to_peers=params.get("propagate_to_peers", False),
            dedup_rgb_radius=float(params.get("dedup_rgb_radius", 0.02)),
        )
    if prop_type == "gated":
        unknown = set(params) - {
            "max_anchor_entropy",
            "min_target_entropy",
            "rgb_radius",
            "rgb_sigma",
            "edge_rgb_radius",
            "connected_only",
            "spatial_sigma_m",
            "max_spatial_radius_m",
            "min_anchors",
            "min_consistency",
            "blend_alpha",
            "propagate_to_peers",
            "dedup_rgb_radius",
        }
        if unknown:
            raise ValueError(f"unknown gated propagation parameters: {sorted(unknown)}")
        sp_sigma = params.get("spatial_sigma_m")
        sp_rad = params.get("max_spatial_radius_m")
        return GatedPropagator(
            max_anchor_entropy=float(params.get("max_anchor_entropy", 0.35)),
            min_target_entropy=float(params.get("min_target_entropy", 0.40)),
            rgb_radius=float(params.get("rgb_radius", 0.12)),
            rgb_sigma=float(params.get("rgb_sigma", 0.05)),
            edge_rgb_radius=float(params.get("edge_rgb_radius", 0.11)),
            connected_only=params.get("connected_only", True),
            spatial_sigma_m=None if sp_sigma is None else float(sp_sigma),
            max_spatial_radius_m=None if sp_rad is None else float(sp_rad),
            min_anchors=params.get("min_anchors", 2),
            min_consistency=float(params.get("min_consistency", 0.80)),
            blend_alpha=float(params.get("blend_alpha", 0.85)),
            propagate_to_peers=params.get("propagate_to_peers", True),
            dedup_rgb_radius=float(params.get("dedup_rgb_radius", 0.02)),
        )
    raise ValueError(f"unknown propagation {prop_type!r}; available: {list(PROPAGATION_TYPES)}")


def validate_propagation_params(prop_type: str, params: dict[str, Any]) -> None:
    build_propagator(prop_type, params)


__all__ = [
    "CrossModalPropagator",
    "GatedPropagator",
    "NaivePropagator",
    "NonePropagator",
    "PROPAGATION_TYPES",
    "build_propagator",
    "validate_propagation_params",
]
