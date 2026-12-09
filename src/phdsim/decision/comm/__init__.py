"""Plug-in outgoing communication policies."""

from __future__ import annotations

from typing import Any

from phdsim.decision.comm.policies import BASE_ID, BroadcastAllComm, SelectiveComm
from phdsim.decision.comm.protocol import AgentRole, CommPolicy
from phdsim.decision.types import FUSION_MODES


COMM_TYPES: tuple[str, ...] = ("broadcast_all", "selective")


def build_comm(comm_type: str, params: dict[str, Any]) -> CommPolicy:
    if comm_type == "broadcast_all":
        unknown = set(params) - {"fusion_mode"}
        if unknown:
            raise ValueError(f"unknown broadcast_all comm parameters: {sorted(unknown)}")
        return BroadcastAllComm(fusion_mode=params.get("fusion_mode", "features_at_base"))
    if comm_type == "selective":
        unknown = set(params) - {
            "peer_rgb_min_entropy",
            "base_deduplicate",
            "base_lidar_mode",
            "base_min_entropy_drop",
            "peer_send_lidar_to_rovers",
            "share_intents",
            "peer_uav_rgb_min_entropy",
            "ugv_to_uav_intents",
            "ugv_to_uav_lidar",
            "fusion_mode",
        }
        if unknown:
            raise ValueError(f"unknown selective comm parameters: {sorted(unknown)}")
        peer_uav_raw = params.get("peer_uav_rgb_min_entropy")
        return SelectiveComm(
            peer_rgb_min_entropy=float(params.get("peer_rgb_min_entropy", 0.5)),
            base_deduplicate=params.get("base_deduplicate", True),
            base_lidar_mode=params.get("base_lidar_mode", "all_new"),
            base_min_entropy_drop=float(params.get("base_min_entropy_drop", 0.05)),
            peer_send_lidar_to_rovers=params.get("peer_send_lidar_to_rovers", False),
            share_intents=params.get("share_intents", True),
            peer_uav_rgb_min_entropy=None if peer_uav_raw is None else float(peer_uav_raw),
            ugv_to_uav_intents=params.get("ugv_to_uav_intents", True),
            ugv_to_uav_lidar=params.get("ugv_to_uav_lidar", False),
            fusion_mode=params.get("fusion_mode", "features_at_base"),
        )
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
    "build_comm",
    "validate_comm_params",
]
