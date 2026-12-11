"""Concrete communication policy plug-ins (add new policies as separate modules here)."""

from __future__ import annotations

from phdsim.decision.comm.policies.broadcast import BroadcastAllComm
from phdsim.decision.comm.policies.selective import SelectiveComm, SelectiveCommConfig

__all__ = [
    "BroadcastAllComm",
    "SelectiveComm",
    "SelectiveCommConfig",
]
