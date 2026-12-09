"""Plug-in candidate site samplers."""

from __future__ import annotations

from typing import Any

from phdsim.core.grid import Cell
from phdsim.decision.sampler.protocol import CandidateSampler
from phdsim.decision.sampler.samplers import (
    DEFAULT_UAV_ALTITUDES_M,
    CoarseToFineSampler,
    LocalPlusRandomSampler,
    RegularGridSampler,
)


SAMPLER_TYPES: tuple[str, ...] = ("regular_grid", "local_plus_random", "coarse_to_fine")


def build_sampler(sampler_type: str, params: dict[str, Any], *, footprint_wh: Cell) -> CandidateSampler:
    if sampler_type == "regular_grid":
        unknown = set(params) - {"stride", "max_radius_m", "max_candidates", "altitudes_m"}
        if unknown:
            raise ValueError(f"unknown regular_grid sampler parameters: {sorted(unknown)}")
        return RegularGridSampler(
            footprint_wh,
            stride=params.get("stride"),
            max_radius_m=params.get("max_radius_m"),
            max_candidates=params.get("max_candidates"),
            altitudes_m=params.get("altitudes_m"),
        )
    if sampler_type == "local_plus_random":
        unknown = set(params) - {
            "stride", "max_radius_m", "n_nearest", "n_random", "max_candidates", "seed", "altitudes_m",
        }
        if unknown:
            raise ValueError(f"unknown local_plus_random sampler parameters: {sorted(unknown)}")
        return LocalPlusRandomSampler(
            footprint_wh,
            stride=params.get("stride", 3),
            max_radius_m=params.get("max_radius_m", 5.0),
            n_nearest=params.get("n_nearest", 6),
            n_random=params.get("n_random", 4),
            max_candidates=params.get("max_candidates"),
            seed=params.get("seed", 0),
            altitudes_m=params.get("altitudes_m"),
        )
    if sampler_type == "coarse_to_fine":
        unknown = set(params) - {
            "coarse_stride", "fine_stride", "top_regions", "fine_radius_cells",
            "scan_budget", "max_radius_m", "altitudes_m",
        }
        if unknown:
            raise ValueError(f"unknown coarse_to_fine sampler parameters: {sorted(unknown)}")
        return CoarseToFineSampler(
            footprint_wh,
            coarse_stride=params.get("coarse_stride", 6),
            fine_stride=params.get("fine_stride", 2),
            top_regions=params.get("top_regions", 2),
            fine_radius_cells=params.get("fine_radius_cells", 3),
            scan_budget=params.get("scan_budget", 16),
            max_radius_m=params.get("max_radius_m"),
            altitudes_m=params.get("altitudes_m"),
        )
    raise ValueError(f"unknown sampler {sampler_type!r}; available: {list(SAMPLER_TYPES)}")


def validate_sampler_params(sampler_type: str, params: dict[str, Any], *, footprint_wh: Cell = (5, 5)) -> None:
    build_sampler(sampler_type, params, footprint_wh=footprint_wh)


__all__ = [
    "CandidateSampler",
    "CoarseToFineSampler",
    "DEFAULT_UAV_ALTITUDES_M",
    "LocalPlusRandomSampler",
    "RegularGridSampler",
    "SAMPLER_TYPES",
    "build_sampler",
    "validate_sampler_params",
]
