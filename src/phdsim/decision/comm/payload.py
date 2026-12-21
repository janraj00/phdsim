"""Shared payload encoding, resolution-aware deduplication, and anchor routing helpers."""

from __future__ import annotations

from collections import defaultdict

from phdsim.belief.semantic_terrain import Capture, Sample
from phdsim.core.grid import Cell
from phdsim.decision.comm.protocol import BASE_ID, AgentRole
from phdsim.decision.types import (
    FUSION_MODES,
    AgentMapState,
    CellPredictionUpdate,
    FusionMode,
    Message,
    ReferenceAnchor,
)


def validate_fusion_mode(fusion_mode: str, owner: str) -> FusionMode:
    if fusion_mode not in FUSION_MODES:
        raise ValueError(f"{owner}.fusion_mode must be one of {FUSION_MODES}")
    return fusion_mode  # type: ignore[return-value]


def subset_capture(capture: Capture, samples: list[Sample], recipient_id: str) -> Capture | None:
    """Wrap a non-empty subset of samples with a deterministic recipient-scoped observation ID."""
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


def lidar_with_neighbors(capture: Capture, selected_xys: set[Cell]) -> list[Sample]:
    """Include 4-connected samples from the same capture so roughness remains computable."""
    if not selected_xys:
        return []
    keep = set(selected_xys)
    for x, y in selected_xys:
        keep.update(((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)))
    return [sample for sample in capture.samples if sample.xy in keep]


def encode_base_predictions(
    capture: Capture,
    selected_xys: list[Cell],
    local_state: AgentMapState,
    fusion_mode: FusionMode,
) -> list[CellPredictionUpdate]:
    """Encode selected cells as prediction updates for predictions_at_base or edge_fusion."""
    grid = local_state.grid
    updates: list[CellPredictionUpdate] = []
    if capture.modality == "rgb":
        sample_rgb = {sample.xy: sample.values for sample in capture.samples}
        for xy in selected_xys:
            pred = local_state.rgb[grid.index(xy)]
            if pred is None:
                continue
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

    mod = capture.modality
    mod_preds = local_state.thermal if (mod == "thermal" and local_state.thermal) else local_state.lidar
    for xy in selected_xys:
        idx = grid.index(xy)
        mod_pred = mod_preds[idx]
        if fusion_mode == "predictions_at_base":
            if mod_pred is not None:
                updates.append(CellPredictionUpdate(xy=xy, mode=mod, prediction=mod_pred))
        elif fusion_mode == "edge_fusion":
            if local_state.rgb[idx] is not None and mod_pred is not None and local_state.fused[idx] is not None:
                updates.append(CellPredictionUpdate(xy=xy, mode="fused", prediction=local_state.fused[idx]))
            elif mod_pred is not None:
                updates.append(CellPredictionUpdate(xy=xy, mode=mod, prediction=mod_pred))
    return updates


def route_anchors(
    sender_id: str,
    tick: int,
    anchors: tuple[ReferenceAnchor, ...],
    peers: tuple[str, ...],
    peer_roles: dict[str, AgentRole],
    *,
    to_peers: bool,
) -> list[Message]:
    """Package confirmed reference anchors for passive base and (optionally) peer UGV rovers."""
    if not anchors:
        return []
    messages = [Message(sender_id=sender_id, recipient_id=BASE_ID, tick=tick, anchors=anchors)]
    if to_peers:
        for peer in peers:
            if peer != sender_id and peer_roles.get(peer) == "ugv":
                messages.append(Message(sender_id=sender_id, recipient_id=peer, tick=tick, anchors=anchors))
    return messages


class SentCellLedger:
    """Per-link deduplication tracker supporting finest-resolution RGB upgrades and ground modalities."""

    def __init__(self) -> None:
        self._rgb_res: dict[tuple[str, str], dict[int, int]] = defaultdict(dict)
        self._ground_idx: dict[tuple[str, str, str], set[int]] = defaultdict(set)

    def rgb_is_new_or_sharper(self, sender_id: str, recipient_id: str, idx: int, resolution_cells: int) -> bool:
        sent = self._rgb_res[(sender_id, recipient_id)]
        return idx not in sent or resolution_cells < sent[idx]

    def mark_rgb(self, sender_id: str, recipient_id: str, idx: int, resolution_cells: int) -> None:
        sent = self._rgb_res[(sender_id, recipient_id)]
        sent[idx] = min(resolution_cells, sent.get(idx, resolution_cells))

    def ground_is_sent(self, sender_id: str, recipient_id: str, modality: str, idx: int) -> bool:
        return idx in self._ground_idx[(sender_id, recipient_id, modality)]

    def mark_ground(self, sender_id: str, recipient_id: str, modality: str, idx: int) -> None:
        self._ground_idx[(sender_id, recipient_id, modality)].add(idx)

    def lidar_is_sent(self, sender_id: str, recipient_id: str, idx: int) -> bool:
        return self.ground_is_sent(sender_id, recipient_id, "lidar", idx)

    def mark_lidar(self, sender_id: str, recipient_id: str, idx: int) -> None:
        self.mark_ground(sender_id, recipient_id, "lidar", idx)
