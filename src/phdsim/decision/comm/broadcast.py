"""Broadcast-all communication baseline transmitting every capture to base and all peers."""

from __future__ import annotations

from phdsim.belief.semantic_terrain import Capture
from phdsim.decision.comm.payload import encode_base_predictions, validate_fusion_mode
from phdsim.decision.comm.protocol import BASE_ID, AgentRole
from phdsim.decision.types import AgentMapState, CellPredictionUpdate, FusionMode, Message, PeerIntent


class BroadcastAllComm:
    """Baseline policy transmitting every new capture/prediction to base and all peers."""

    def __init__(self, *, fusion_mode: FusionMode = "features_at_base"):
        self.fusion_mode: FusionMode = validate_fusion_mode(fusion_mode, "broadcast_all")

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
        del sender_role, peer_roles
        if not new_captures:
            return []
        messages: list[Message] = []
        if self.fusion_mode == "features_at_base":
            messages.append(
                Message(sender_id=sender_id, recipient_id=BASE_ID, tick=tick, captures=new_captures)
            )
        else:
            preds: list[CellPredictionUpdate] = []
            for cap in new_captures:
                xys = [sample.xy for sample in cap.samples]
                preds.extend(encode_base_predictions(cap, xys, local_state, self.fusion_mode))
            if preds:
                messages.append(
                    Message(sender_id=sender_id, recipient_id=BASE_ID, tick=tick, predictions=tuple(preds))
                )
        for peer in peers:
            if peer != sender_id:
                messages.append(
                    Message(sender_id=sender_id, recipient_id=peer, tick=tick, captures=new_captures)
                )
        return messages

    def select_intent(
        self,
        sender_id: str,
        tick: int,
        intent: PeerIntent,
        peers: tuple[str, ...],
        peer_roles: dict[str, AgentRole],
    ) -> list[Message]:
        return [
            Message(sender_id=sender_id, recipient_id=peer, tick=tick, intents=(intent,))
            for peer in peers
            if peer != sender_id and (peer_roles.get(peer) == intent.role or intent.role == "ugv")
        ]
