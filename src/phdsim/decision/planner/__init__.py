"""Plug-in rover acquisition planners."""

from __future__ import annotations

from typing import Any

from phdsim.decision.planner.beam import RecedingHorizonBeamPlanner
from phdsim.decision.planner.greedy import GreedyRoverPlanner
from phdsim.decision.planner.protocol import RoverPlanner


PLANNER_TYPES: tuple[str, ...] = ("greedy", "receding_horizon_beam")


def build_planner(planner_type: str, params: dict[str, Any]) -> RoverPlanner:
    if planner_type == "greedy":
        unknown = set(params) - {"min_site_gain"}
        if unknown:
            raise ValueError(f"unknown greedy planner parameters: {sorted(unknown)}")
        return GreedyRoverPlanner(min_site_gain=float(params.get("min_site_gain", 0.0)))
    if planner_type == "receding_horizon_beam":
        unknown = set(params) - {"horizon", "beam_width", "min_site_gain", "discount", "objective"}
        if unknown:
            raise ValueError(f"unknown receding_horizon_beam planner parameters: {sorted(unknown)}")
        return RecedingHorizonBeamPlanner(
            horizon=params.get("horizon", 3),
            beam_width=params.get("beam_width", 5),
            min_site_gain=float(params.get("min_site_gain", 0.0)),
            discount=float(params.get("discount", 1.0)),
            objective=params.get("objective", "rate"),
        )
    raise ValueError(f"unknown planner {planner_type!r}; available: {list(PLANNER_TYPES)}")


def validate_planner_params(planner_type: str, params: dict[str, Any]) -> None:
    build_planner(planner_type, params)


__all__ = [
    "GreedyRoverPlanner",
    "PLANNER_TYPES",
    "RecedingHorizonBeamPlanner",
    "RoverPlanner",
    "build_planner",
    "validate_planner_params",
]
