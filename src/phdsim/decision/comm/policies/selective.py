"""Selective communication policy with typed config, resolution upgrades, and fusion modes."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from phdsim.belief.semantic_terrain import Capture, Sample
from phdsim.core.grid import Cell
from phdsim.decision.acquisition.semantic import cell_uncertainty
from phdsim.decision.comm.payload import (
    SentCellLedger,
    encode_base_predictions,
    lidar_with_neighbors,
    subset_capture,
    validate_fusion_mode,
)
from phdsim.decision.comm.protocol import BASE_ID, AgentRole
from phdsim.decision.types import AgentMapState, CellPredictionUpdate, FusionMode, Message, PeerIntent


_LIDAR_BASE_MODES = ("all_new", "improved_only")


@dataclass(frozen=True)
class SelectiveCommConfig:
    """Validated configuration for SelectiveComm base and peer routing rules."""

    peer_rgb_min_entropy: float = 0.5
    base_deduplicate: bool = True
    base_lidar_mode: str = "all_new"
    base_min_entropy_drop: float = 0.05
    peer_send_lidar_to_rovers: bool = False
    share_intents: bool = True
    peer_uav_rgb_min_entropy: float | None = None
    ugv_to_uav_intents: bool = True
    ugv_to_uav_lidar: bool = False
    fusion_mode: FusionMode = "features_at_base"

    def __post_init__(self) -> None:
        if not isfinite(self.peer_rgb_min_entropy) or not (0.0 <= self.peer_rgb_min_entropy <= 1.0):
            raise ValueError("selective.peer_rgb_min_entropy must be finite and in [0, 1]")
        if not isinstance(self.base_deduplicate, bool):
            raise ValueError("selective.base_deduplicate must be a boolean")
        if self.base_lidar_mode not in _LIDAR_BASE_MODES:
            raise ValueError(f"selective.base_lidar_mode must be one of {_LIDAR_BASE_MODES}")
        if not isfinite(self.base_min_entropy_drop) or self.base_min_entropy_drop < 0.0:
            raise ValueError("selective.base_min_entropy_drop must be finite and nonnegative")
        if not isinstance(self.peer_send_lidar_to_rovers, bool):
            raise ValueError("selective.peer_send_lidar_to_rovers must be a boolean")
        if not isinstance(self.share_intents, bool):
            raise ValueError("selective.share_intents must be a boolean")
        if self.peer_uav_rgb_min_entropy is not None and (
            not isfinite(self.peer_uav_rgb_min_entropy) or not (0.0 <= self.peer_uav_rgb_min_entropy <= 1.0)
        ):
            raise ValueError("selective.peer_uav_rgb_min_entropy must be null or in [0, 1]")
        if not isinstance(self.ugv_to_uav_intents, bool):
            raise ValueError("selective.ugv_to_uav_intents must be a boolean")
        if not isinstance(self.ugv_to_uav_lidar, bool):
            raise ValueError("selective.ugv_to_uav_lidar must be a boolean")
        validate_fusion_mode(self.fusion_mode, "selective")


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
        self.config = SelectiveCommConfig(
            peer_rgb_min_entropy=float(peer_rgb_min_entropy),
            base_deduplicate=base_deduplicate,
            base_lidar_mode=base_lidar_mode,
            base_min_entropy_drop=float(base_min_entropy_drop),
            peer_send_lidar_to_rovers=peer_send_lidar_to_rovers,
            share_intents=share_intents,
            peer_uav_rgb_min_entropy=(
                None if peer_uav_rgb_min_entropy is None else float(peer_uav_rgb_min_entropy)
            ),
            ugv_to_uav_intents=ugv_to_uav_intents,
            ugv_to_uav_lidar=ugv_to_uav_lidar,
            fusion_mode=fusion_mode,
        )
        self.fusion_mode = self.config.fusion_mode
        self._ledger = SentCellLedger()

    def _select_base_xys(self, sender_id: str, capture: Capture, local_state: AgentMapState) -> list[Cell]:
        grid = local_state.grid
        cfg = self.config
        if capture.modality == "rgb":
            res = capture.resolution_cells
            selected: list[Cell] = []
            for sample in capture.samples:
                idx = grid.index(sample.xy)
                if not cfg.base_deduplicate or self._ledger.rgb_is_new_or_sharper(sender_id, BASE_ID, idx, res):
                    selected.append(sample.xy)
                    self._ledger.mark_rgb(sender_id, BASE_ID, idx, res)
            return selected

        mod = capture.modality
        if cfg.base_lidar_mode == "all_new":
            return [
                sample.xy
                for sample in capture.samples
                if not cfg.base_deduplicate
                or not self._ledger.ground_is_sent(sender_id, BASE_ID, mod, grid.index(sample.xy))
            ]

        selected = []
        for sample in capture.samples:
            idx = grid.index(sample.xy)
            if cfg.base_deduplicate and self._ledger.ground_is_sent(sender_id, BASE_ID, mod, idx):
                continue
            rgb_pred = local_state.rgb[idx]
            fused_pred = local_state.fused[idx]
            if fused_pred is None:
                continue
            if rgb_pred is None or fused_pred.label != rgb_pred.label:
                selected.append(sample.xy)
                continue
            if cell_uncertainty(rgb_pred) - cell_uncertainty(fused_pred) >= cfg.base_min_entropy_drop:
                selected.append(sample.xy)
        return selected

    def _build_base_message(
        self,
        sender_id: str,
        tick: int,
        new_captures: tuple[Capture, ...],
        local_state: AgentMapState,
    ) -> Message | None:
        grid = local_state.grid
        if self.config.fusion_mode == "features_at_base":
            base_caps: list[Capture] = []
            for cap in new_captures:
                xys = self._select_base_xys(sender_id, cap, local_state)
                if cap.modality == "rgb":
                    xy_set = set(xys)
                    selected = [sample for sample in cap.samples if sample.xy in xy_set]
                elif cap.modality == "lidar":
                    selected = lidar_with_neighbors(cap, set(xys))
                    for sample in selected:
                        self._ledger.mark_ground(sender_id, BASE_ID, "lidar", grid.index(sample.xy))
                else:
                    xy_set = set(xys)
                    selected = [sample for sample in cap.samples if sample.xy in xy_set]
                    for sample in selected:
                        self._ledger.mark_ground(sender_id, BASE_ID, cap.modality, grid.index(sample.xy))
                filtered = subset_capture(cap, selected, BASE_ID)
                if filtered is not None:
                    base_caps.append(filtered)
            if base_caps:
                return Message(sender_id=sender_id, recipient_id=BASE_ID, tick=tick, captures=tuple(base_caps))
            return None

        base_preds: list[CellPredictionUpdate] = []
        for cap in new_captures:
            xys = self._select_base_xys(sender_id, cap, local_state)
            updates = encode_base_predictions(cap, xys, local_state, self.config.fusion_mode)
            if cap.modality != "rgb":
                for upd in updates:
                    self._ledger.mark_ground(sender_id, BASE_ID, cap.modality, grid.index(upd.xy))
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
        res = capture.resolution_cells
        selected: list[Sample] = []
        for sample in capture.samples:
            idx = grid.index(sample.xy)
            if not self._ledger.rgb_is_new_or_sharper(sender_id, peer_id, idx, res):
                continue
            photo = local_state.rgb[idx]
            if photo is not None and cell_uncertainty(photo) >= min_entropy:
                selected.append(sample)
                self._ledger.mark_rgb(sender_id, peer_id, idx, res)
        return subset_capture(capture, selected, peer_id)

    def _filter_lidar_to_peer(
        self,
        sender_id: str,
        peer_id: str,
        capture: Capture,
        local_state: AgentMapState,
    ) -> Capture | None:
        if capture.modality == "rgb":
            return None
        grid = local_state.grid
        mod = capture.modality
        selected_xys = {
            s.xy
            for s in capture.samples
            if not self._ledger.ground_is_sent(sender_id, peer_id, mod, grid.index(s.xy))
        }
        selected = (
            lidar_with_neighbors(capture, selected_xys)
            if mod == "lidar"
            else [s for s in capture.samples if s.xy in selected_xys]
        )
        for sample in selected:
            self._ledger.mark_ground(sender_id, peer_id, mod, grid.index(sample.xy))
        return subset_capture(capture, selected, peer_id)

    def _peer_rgb_threshold(self, target_role: AgentRole | None) -> float | None:
        if target_role == "ugv":
            return self.config.peer_rgb_min_entropy
        if target_role == "uav":
            return self.config.peer_uav_rgb_min_entropy
        return None

    def _should_send_lidar(self, target_role: AgentRole | None) -> bool:
        return (target_role == "ugv" and self.config.peer_send_lidar_to_rovers) or (
            target_role == "uav" and self.config.ugv_to_uav_lidar
        )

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
        base_msg = self._build_base_message(sender_id, tick, new_captures, local_state)
        if base_msg is not None:
            messages.append(base_msg)

        for peer in peers:
            if peer == sender_id:
                continue
            target_role = peer_roles.get(peer)
            if sender_role == "uav":
                threshold = self._peer_rgb_threshold(target_role)
                if threshold is None:
                    continue
                peer_caps = [
                    filtered for cap in new_captures
                    if (filtered := self._filter_rgb_to_peer(sender_id, peer, cap, local_state, threshold)) is not None
                ]
            elif sender_role == "ugv":
                if not self._should_send_lidar(target_role):
                    continue
                peer_caps = [
                    filtered for cap in new_captures
                    if (filtered := self._filter_lidar_to_peer(sender_id, peer, cap, local_state)) is not None
                ]
            else:
                continue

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
        cfg = self.config
        messages: list[Message] = []
        for peer in peers:
            if peer == sender_id:
                continue
            target_role = peer_roles.get(peer)
            allow = (
                (intent.role == "ugv" and target_role == "ugv" and cfg.share_intents)
                or (intent.role == "ugv" and target_role == "uav" and cfg.ugv_to_uav_intents)
                or (intent.role == "uav" and target_role == "uav" and cfg.share_intents)
            )
            if allow:
                messages.append(Message(sender_id=sender_id, recipient_id=peer, tick=tick, intents=(intent,)))
        return messages
