"""Communication policies deciding what UAV and UGV agents send to base and peers."""

from __future__ import annotations

from collections import defaultdict
from math import isfinite

from phdsim.belief.semantic_terrain import Capture, Grid, Sample
from phdsim.decision.acquisition.semantic import cell_uncertainty
from phdsim.decision.comm.protocol import AgentRole
from phdsim.decision.types import (
    FUSION_MODES,
    AgentMapState,
    CellPredictionUpdate,
    FusionMode,
    Message,
    PeerIntent,
)


BASE_ID = "base"
_LIDAR_BASE_MODES = ("all_new", "improved_only")


def _validate_fusion_mode(fusion_mode: str, owner: str) -> FusionMode:
    if fusion_mode not in FUSION_MODES:
        raise ValueError(f"{owner}.fusion_mode must be one of {FUSION_MODES}")
    return fusion_mode  # type: ignore[return-value]


def _subset_capture(capture: Capture, samples: list[Sample], recipient_id: str) -> Capture | None:
    if not samples:
        return None
    if len(samples) == len(capture.samples):
        return capture
    return Capture(
        observation_id=f"{capture.observation_id}:sub:{recipient_id}",
        sensor_id=capture.sensor_id,
        modality=capture.modality,
        capture_tick=capture.capture_tick,
        samples=tuple(samples),
        resolution_cells=capture.resolution_cells,
    )


def _lidar_with_neighbors(capture: Capture, selected_xys: set[tuple[int, int]]) -> list[Sample]:
    """Include 4-connected samples from the same capture so roughness remains computable."""
    if not selected_xys:
        return []
    keep = set(selected_xys)
    for x, y in selected_xys:
        keep.update(((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)))
    return [sample for sample in capture.samples if sample.xy in keep]


def _predictions_for_base(
    capture: Capture,
    selected_xys: list[tuple[int, int]],
    local_state: AgentMapState,
    fusion_mode: FusionMode,
) -> list[CellPredictionUpdate]:
    grid = local_state.grid
    updates: list[CellPredictionUpdate] = []
    if capture.modality == "rgb":
        sample_rgb = {sample.xy: sample.values for sample in capture.samples}
        for xy in selected_xys:
            pred = local_state.rgb[grid.index(xy)]
            if pred is not None:
                rgb_vals = sample_rgb.get(xy)
                rgb_cue = (rgb_vals[0], rgb_vals[1], rgb_vals[2]) if rgb_vals is not None and len(rgb_vals) == 3 else None
                updates.append(
                    CellPredictionUpdate(
                        xy=xy,
                        mode="rgb",
                        prediction=pred,
                        resolution_cells=capture.resolution_cells,
                        rgb=rgb_cue,
                    )
                )
        return updates

    for xy in selected_xys:
        idx = grid.index(xy)
        if fusion_mode == "predictions_at_base":
            pred = local_state.lidar[idx]
            if pred is not None:
                updates.append(CellPredictionUpdate(xy=xy, mode="lidar", prediction=pred))
        elif fusion_mode == "edge_fusion":
            if local_state.rgb[idx] is not None and local_state.lidar[idx] is not None and local_state.fused[idx] is not None:
                updates.append(CellPredictionUpdate(xy=xy, mode="fused", prediction=local_state.fused[idx]))
            elif local_state.lidar[idx] is not None:
                updates.append(CellPredictionUpdate(xy=xy, mode="lidar", prediction=local_state.lidar[idx]))
    return updates


class BroadcastAllComm:
    """Baseline policy transmitting every new capture/prediction to base and all peers."""

    def __init__(self, *, fusion_mode: FusionMode = "features_at_base"):
        self.fusion_mode: FusionMode = _validate_fusion_mode(fusion_mode, "broadcast_all")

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
                preds.extend(_predictions_for_base(cap, xys, local_state, self.fusion_mode))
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


class SelectiveComm:
    """Selective policy filtering duplicate base updates and low-value peer traffic."""

    def __init__(
        self,
        *,
        peer_rgb_min_entropy: float = 0.5,
        base_deduplicate: bool = True,
        base_lidar_mode: str = "all_new",
        base_min_entropy_drop: float = 0.05,
        peer_send_lidar_to_rovers: bool = False,
        share_intents: bool = True,
        peer_uav_rgb_min_entropy: float | None = None,
        ugv_to_uav_intents: bool = True,
        ugv_to_uav_lidar: bool = False,
        fusion_mode: FusionMode = "features_at_base",
    ):
        if not isfinite(peer_rgb_min_entropy) or not (0.0 <= peer_rgb_min_entropy <= 1.0):
            raise ValueError("selective.peer_rgb_min_entropy must be finite and in [0, 1]")
        if not isinstance(base_deduplicate, bool):
            raise ValueError("selective.base_deduplicate must be a boolean")
        if base_lidar_mode not in _LIDAR_BASE_MODES:
            raise ValueError(f"selective.base_lidar_mode must be one of {_LIDAR_BASE_MODES}")
        if not isfinite(base_min_entropy_drop) or base_min_entropy_drop < 0.0:
            raise ValueError("selective.base_min_entropy_drop must be finite and nonnegative")
        if not isinstance(peer_send_lidar_to_rovers, bool):
            raise ValueError("selective.peer_send_lidar_to_rovers must be a boolean")
        if not isinstance(share_intents, bool):
            raise ValueError("selective.share_intents must be a boolean")
        if peer_uav_rgb_min_entropy is not None and (
            not isfinite(peer_uav_rgb_min_entropy) or not (0.0 <= peer_uav_rgb_min_entropy <= 1.0)
        ):
            raise ValueError("selective.peer_uav_rgb_min_entropy must be null or in [0, 1]")
        if not isinstance(ugv_to_uav_intents, bool):
            raise ValueError("selective.ugv_to_uav_intents must be a boolean")
        if not isinstance(ugv_to_uav_lidar, bool):
            raise ValueError("selective.ugv_to_uav_lidar must be a boolean")
        self.fusion_mode: FusionMode = _validate_fusion_mode(fusion_mode, "selective")

        self.peer_rgb_min_entropy = float(peer_rgb_min_entropy)
        self.base_deduplicate = base_deduplicate
        self.base_lidar_mode = base_lidar_mode
        self.base_min_entropy_drop = float(base_min_entropy_drop)
        self.peer_send_lidar_to_rovers = peer_send_lidar_to_rovers
        self.share_intents = share_intents
        self.peer_uav_rgb_min_entropy = (
            None if peer_uav_rgb_min_entropy is None else float(peer_uav_rgb_min_entropy)
        )
        self.ugv_to_uav_intents = ugv_to_uav_intents
        self.ugv_to_uav_lidar = ugv_to_uav_lidar

        self._sent_base_rgb: dict[str, dict[int, int]] = defaultdict(dict)
        self._sent_base_lidar: dict[str, set[int]] = defaultdict(set)
        self._sent_peer_rgb: dict[tuple[str, str], dict[int, int]] = defaultdict(dict)
        self._sent_peer_lidar: dict[tuple[str, str], set[int]] = defaultdict(set)

    def _select_base_xys(
        self,
        sender_id: str,
        capture: Capture,
        local_state: AgentMapState,
    ) -> list[tuple[int, int]]:
        grid: Grid = local_state.grid
        if capture.modality == "rgb":
            sent = self._sent_base_rgb[sender_id]
            res = capture.resolution_cells
            selected_xys: list[tuple[int, int]] = []
            for sample in capture.samples:
                idx = grid.index(sample.xy)
                if not self.base_deduplicate or idx not in sent or res < sent[idx]:
                    selected_xys.append(sample.xy)
                    sent[idx] = min(res, sent.get(idx, res))
            return selected_xys

        sent_l = self._sent_base_lidar[sender_id]
        if self.base_lidar_mode == "all_new":
            selected_xys = [
                sample.xy for sample in capture.samples
                if not self.base_deduplicate or grid.index(sample.xy) not in sent_l
            ]
        else:
            selected_xys = []
            for sample in capture.samples:
                idx = grid.index(sample.xy)
                if self.base_deduplicate and idx in sent_l:
                    continue
                rgb_pred = local_state.rgb[idx]
                fused_pred = local_state.fused[idx]
                if fused_pred is None:
                    continue
                if rgb_pred is None or fused_pred.label != rgb_pred.label:
                    selected_xys.append(sample.xy)
                    continue
                drop = cell_uncertainty(rgb_pred) - cell_uncertainty(fused_pred)
                if drop >= self.base_min_entropy_drop:
                    selected_xys.append(sample.xy)
        return selected_xys

    def _filter_base_message(
        self,
        sender_id: str,
        tick: int,
        new_captures: tuple[Capture, ...],
        local_state: AgentMapState,
    ) -> Message | None:
        grid = local_state.grid
        if self.fusion_mode == "features_at_base":
            base_caps: list[Capture] = []
            for cap in new_captures:
                xys = self._select_base_xys(sender_id, cap, local_state)
                if cap.modality == "rgb":
                    xy_set = set(xys)
                    selected = [sample for sample in cap.samples if sample.xy in xy_set]
                else:
                    selected = _lidar_with_neighbors(cap, set(xys))
                    sent_l = self._sent_base_lidar[sender_id]
                    for sample in selected:
                        sent_l.add(grid.index(sample.xy))
                filtered = _subset_capture(cap, selected, BASE_ID)
                if filtered is not None:
                    base_caps.append(filtered)
            if base_caps:
                return Message(sender_id=sender_id, recipient_id=BASE_ID, tick=tick, captures=tuple(base_caps))
            return None

        base_preds: list[CellPredictionUpdate] = []
        for cap in new_captures:
            xys = self._select_base_xys(sender_id, cap, local_state)
            updates = _predictions_for_base(cap, xys, local_state, self.fusion_mode)
            if cap.modality == "lidar":
                sent_l = self._sent_base_lidar[sender_id]
                for upd in updates:
                    sent_l.add(grid.index(upd.xy))
            base_preds.extend(updates)
        if base_preds:
            return Message(sender_id=sender_id, recipient_id=BASE_ID, tick=tick, predictions=tuple(base_preds))
        return None

    def _filter_rgb_to_peer(
        self,
        sender_id: str,
        peer_id: str,
        capture: Capture,
        local_state: AgentMapState,
        min_entropy: float,
    ) -> Capture | None:
        if capture.modality != "rgb":
            return None
        grid = local_state.grid
        sent = self._sent_peer_rgb[(sender_id, peer_id)]
        res = capture.resolution_cells
        selected: list[Sample] = []
        for sample in capture.samples:
            idx = grid.index(sample.xy)
            if idx in sent and res >= sent[idx]:
                continue
            photo = local_state.rgb[idx]
            if photo is None:
                continue
            if cell_uncertainty(photo) >= min_entropy:
                selected.append(sample)
                sent[idx] = min(res, sent.get(idx, res))
        return _subset_capture(capture, selected, peer_id)

    def _filter_lidar_to_peer(
        self,
        sender_id: str,
        peer_id: str,
        capture: Capture,
        local_state: AgentMapState,
    ) -> Capture | None:
        if capture.modality != "lidar":
            return None
        grid = local_state.grid
        sent = self._sent_peer_lidar[(sender_id, peer_id)]
        selected_xys = {s.xy for s in capture.samples if grid.index(s.xy) not in sent}
        selected = _lidar_with_neighbors(capture, selected_xys)
        for sample in selected:
            sent.add(grid.index(sample.xy))
        return _subset_capture(capture, selected, peer_id)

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
        messages: list[Message] = []
        base_msg = self._filter_base_message(sender_id, tick, new_captures, local_state)
        if base_msg is not None:
            messages.append(base_msg)

        if sender_role == "uav":
            for peer in peers:
                if peer == sender_id:
                    continue
                target_role = peer_roles.get(peer)
                if target_role == "ugv":
                    threshold = self.peer_rgb_min_entropy
                elif target_role == "uav" and self.peer_uav_rgb_min_entropy is not None:
                    threshold = self.peer_uav_rgb_min_entropy
                else:
                    continue
                peer_caps = [
                    filtered for cap in new_captures
                    if (filtered := self._filter_rgb_to_peer(sender_id, peer, cap, local_state, threshold)) is not None
                ]
                if peer_caps:
                    messages.append(
                        Message(sender_id=sender_id, recipient_id=peer, tick=tick, captures=tuple(peer_caps))
                    )
        elif sender_role == "ugv":
            for peer in peers:
                if peer == sender_id:
                    continue
                target_role = peer_roles.get(peer)
                send_lidar = (
                    (target_role == "ugv" and self.peer_send_lidar_to_rovers)
                    or (target_role == "uav" and self.ugv_to_uav_lidar)
                )
                if not send_lidar:
                    continue
                peer_caps = [
                    filtered for cap in new_captures
                    if (filtered := self._filter_lidar_to_peer(sender_id, peer, cap, local_state)) is not None
                ]
                if peer_caps:
                    messages.append(
                        Message(sender_id=sender_id, recipient_id=peer, tick=tick, captures=tuple(peer_caps))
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
        messages: list[Message] = []
        for peer in peers:
            if peer == sender_id:
                continue
            target_role = peer_roles.get(peer)
            if intent.role == "ugv":
                if (target_role == "ugv" and self.share_intents) or (
                    target_role == "uav" and self.ugv_to_uav_intents
                ):
                    messages.append(Message(sender_id=sender_id, recipient_id=peer, tick=tick, intents=(intent,)))
            elif intent.role == "uav" and target_role == "uav" and self.share_intents:
                messages.append(Message(sender_id=sender_id, recipient_id=peer, tick=tick, intents=(intent,)))
        return messages
