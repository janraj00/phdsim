"""Shared immutable data structures for decentralized acquisition and communication."""

from __future__ import annotations

from dataclasses import dataclass
from math import dist
from typing import Literal

from phdsim.belief.semantic_terrain import Capture, Grid, Mode, Prediction
from phdsim.core.grid import Cell
from phdsim.decision.acquisition.semantic import AerialTransit
from phdsim.planning.coverage_sweep import Capture as PlannedCapture, CaptureSite, Plot, SweepRobot
from phdsim.planning.x500_trajectory import x500_flight


AgentRole = Literal["uav", "ugv"]
FusionMode = Literal["features_at_base", "predictions_at_base", "edge_fusion"]
FUSION_MODES: tuple[FusionMode, ...] = ("features_at_base", "predictions_at_base", "edge_fusion")
ROVER_SENSOR_HEIGHT_M = 0.8


@dataclass(frozen=True)
class CandidateSite:
    """A candidate sensing site together with its row-major grid cell indices."""

    site: CaptureSite
    cell_indices: tuple[int, ...]
    standoff_m: float = ROVER_SENSOR_HEIGHT_M
    nominal_footprint_wh: Cell | None = None


@dataclass(frozen=True)
class ScoredCandidate:
    """Estimated value of visiting a candidate site, with per-cell breakdown."""

    candidate: CandidateSite
    score: float
    cell_scores: dict[int, float]
    uncertainty: float = 0.0
    cell_coverage: dict[int, float] | None = None


@dataclass(frozen=True)
class PeerIntent:
    """Lightweight commitment metadata indicating an active target of an agent."""

    agent_id: str
    site: CaptureSite
    finish_tick: int
    role: AgentRole = "ugv"
    standoff_m: float = ROVER_SENSOR_HEIGHT_M


@dataclass(frozen=True)
class RoverState:
    """Current kinematic and budget state of a planning agent (UGV or UAV)."""

    robot: SweepRobot
    position: Cell
    energy_reserved: float
    deadline: int
    role: AgentRole = "ugv"
    altitude_m: float = ROVER_SENSOR_HEIGHT_M
    fov_deg: float = 60.0


@dataclass(frozen=True)
class PlannedAssignment:
    """Next scheduled sensing action for either a ground rover or an aerial drone."""

    agent_id: str
    role: AgentRole
    origin_xy: Cell
    origin_altitude_m: float
    site: CaptureSite
    standoff_m: float
    nominal_footprint_wh: Cell | None
    start_tick: int
    arrival_tick: int
    finish_tick: int
    travel_m: float
    move_energy: float
    capture_energy: float
    transit: AerialTransit | None = None

    @property
    def total_energy(self) -> float:
        return self.move_energy + self.capture_energy

    @property
    def capture(self) -> PlannedCapture:
        return PlannedCapture(
            self.site,
            self.start_tick,
            self.arrival_tick,
            self.finish_tick,
            self.travel_m,
            self.move_energy,
            self.capture_energy,
        )


def transition_cost(
    agent: RoverState,
    from_xy: Cell,
    from_altitude_m: float,
    to_xy: Cell,
    to_altitude_m: float,
    cell_size_m: float,
) -> tuple[float, int, float, AerialTransit | None]:
    """Return (travel_m, travel_ticks, move_energy, optional AerialTransit)."""
    horizontal_m = dist(from_xy, to_xy) * cell_size_m
    if agent.role == "uav":
        climb_m = to_altitude_m - from_altitude_m
        profile = x500_flight(horizontal_m, climb_m)
        move_energy = (horizontal_m + abs(climb_m)) * agent.robot.move_energy_per_m
        return horizontal_m, profile.travel_ticks, move_energy, AerialTransit(from_xy, from_altitude_m, profile)
    travel_ticks = agent.robot.travel_ticks(horizontal_m)
    move_energy = horizontal_m * agent.robot.move_energy_per_m
    return horizontal_m, travel_ticks, move_energy, None


@dataclass(frozen=True)
class ReferenceAnchor:
    """Confirmed rover reference example pairing local RGB appearance with fused belief."""

    xy: Cell
    rgb: tuple[float, float, float]
    probabilities: tuple[float, ...]
    label: str
    entropy: float
    observation_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class AgentMapState:
    """Read-only snapshot of one agent's local semantic map and known peer state."""

    grid: Grid
    plot: Plot
    rgb: tuple[Prediction | None, ...]
    lidar: tuple[Prediction | None, ...]
    fused: tuple[Prediction | None, ...]
    peer_intents: tuple[PeerIntent, ...]
    visited_sites: frozenset[CaptureSite]
    blocked_cells: frozenset[int]
    aerial_detail: tuple[float, ...] = ()
    rover_covered_cells: frozenset[int] = frozenset()
    propagated_cells: frozenset[int] = frozenset()
    agent_id: str = ""
    rgb_features: tuple[tuple[float, float, float] | None, ...] = ()
    thermal: tuple[Prediction | None, ...] = ()
    agent_modality: str = "lidar"

    def own_ground_preds(self) -> tuple[Prediction | None, ...]:
        """Return predictions for this ground agent's own sensing modality (lidar or thermal)."""
        if self.agent_modality == "thermal" and self.thermal:
            return self.thermal
        return self.lidar


@dataclass(frozen=True)
class CellPredictionUpdate:
    """Single-cell semantic prediction transmitted from an edge agent to base."""

    xy: Cell
    mode: Mode
    prediction: Prediction
    resolution_cells: int = 1
    rgb: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class Message:
    """Explicit point-to-point message carrying sensor samples, predictions, anchors, and/or intents."""

    sender_id: str
    recipient_id: str
    tick: int
    captures: tuple[Capture, ...] = ()
    intents: tuple[PeerIntent, ...] = ()
    predictions: tuple[CellPredictionUpdate, ...] = ()
    anchors: tuple[ReferenceAnchor, ...] = ()

    @property
    def cell_count(self) -> int:
        return sum(len(capture.samples) for capture in self.captures) + len(self.predictions) + len(self.anchors)

    def replay_record(self) -> dict:
        modalities = sorted(
            {capture.modality for capture in self.captures}
            | {update.mode for update in self.predictions}
            | ({"anchor"} if self.anchors else set())
        )
        return {
            "from": self.sender_id,
            "to": self.recipient_id,
            "cells": self.cell_count,
            "feature_cells": sum(len(capture.samples) for capture in self.captures),
            "pred_cells": len(self.predictions),
            "anchors": len(self.anchors),
            "modalities": modalities,
            "intents": len(self.intents),
        }
