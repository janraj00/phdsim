"""Protocol and core identifiers for outgoing communication policies."""

from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from phdsim.belief.semantic_terrain import Capture
from phdsim.decision.types import AgentMapState, Message, PeerIntent


BASE_ID = "base"
AgentRole = Literal["uav", "ugv"]


@runtime_checkable
class CommPolicy(Protocol):
    """Decide which captures, predictions, and intents an agent transmits."""

    def select_after_capture(
        self,
        sender_id: str,
        sender_role: AgentRole,
        tick: int,
        new_captures: tuple[Capture, ...],
        local_state: AgentMapState,
        peers: tuple[str, ...],
        peer_roles: dict[str, AgentRole],
    ) -> list[Message]:
        ...

    def select_intent(
        self,
        sender_id: str,
        tick: int,
        intent: PeerIntent,
        peers: tuple[str, ...],
        peer_roles: dict[str, AgentRole],
    ) -> list[Message]:
        ...
