"""Plug-in outgoing communication policies."""

from __future__ import annotations

from dataclasses import fields
from typing import Any

from phdsim.decision.comm.broadcast import BroadcastAllComm
from phdsim.decision.comm.payload import SentCellLedger, route_anchors
from phdsim.decision.comm.protocol import BASE_ID, AgentRole, CommPolicy
from phdsim.decision.comm.selective import SelectiveComm, SelectiveCommConfig
from phdsim.decision.types import FUSION_MODES


COMM_TYPES: tuple[str, ...] = ("broadcast_all", "selective")
_SELECTIVE_ALLOWED = {f.name for f in fields(SelectiveCommConfig)}


def build_comm(comm_type: str, params: dict[str, Any]) -> CommPolicy:
    if comm_type == "broadcast_all":
        unknown = set(params) - {"fusion_mode"}
        if unknown:
            raise ValueError(f"unknown broadcast_all comm parameters: {sorted(unknown)}")
        return BroadcastAllComm(fusion_mode=params.get("fusion_mode", "features_at_base"))
    if comm_type == "selective":
        unknown = set(params) - _SELECTIVE_ALLOWED
        if unknown:
            raise ValueError(f"unknown selective comm parameters: {sorted(unknown)}")
        return SelectiveComm(**params)
    raise ValueError(f"unknown comm policy {comm_type!r}; available: {list(COMM_TYPES)}")


def validate_comm_params(comm_type: str, params: dict[str, Any]) -> None:
    build_comm(comm_type, params)


__all__ = [
    "AgentRole",
    "BASE_ID",
    "BroadcastAllComm",
    "COMM_TYPES",
    "CommPolicy",
    "FUSION_MODES",
    "SelectiveComm",
    "SelectiveCommConfig",
    "SentCellLedger",
    "build_comm",
    "route_anchors",
    "validate_comm_params",
]
