"""Cross-modal propagators: none (baseline), naive (ungated), and 3-gate selective propagation."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable
from math import exp, isfinite, sqrt

from phdsim.belief.semantic_terrain import Grid, Prediction
from phdsim.decision.acquisition.semantic import cell_uncertainty
from phdsim.decision.types import AgentMapState, ReferenceAnchor


def _rgb_dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _spatial_dist_m(a: tuple[int, int], b: tuple[int, int], cell_size_m: float) -> float:
    return sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) * cell_size_m


def _cluster_seed_prototypes(
    seed_indices: list[int],
    rgb_features: tuple[tuple[float, float, float] | None, ...],
    cluster_radius: float = 0.04,
) -> list[tuple[tuple[float, float, float], list[int]]]:
    """Group visually similar seed cells inside one candidate footprint into compact RGB prototypes."""
    clusters: list[list[int]] = []
    sums: list[list[float]] = []
    for idx in seed_indices:
        vec = rgb_features[idx]
        if vec is None:
            continue
        placed = False
        for ci, members in enumerate(clusters):
            k = len(members)
            mean_rgb = (sums[ci][0] / k, sums[ci][1] / k, sums[ci][2] / k)
            if _rgb_dist(vec, mean_rgb) <= cluster_radius:
                members.append(idx)
                sums[ci][0] += vec[0]
                sums[ci][1] += vec[1]
                sums[ci][2] += vec[2]
                placed = True
                break
        if not placed:
            clusters.append([idx])
            sums.append([vec[0], vec[1], vec[2]])
    return [
        ((sums[ci][0] / len(members), sums[ci][1] / len(members), sums[ci][2] / len(members)), members)
        for ci, members in enumerate(clusters)
    ]


class NonePropagator:
    """No-op baseline propagator."""

    propagate_to_peers: bool = False

    def extract_anchors(
        self,
        sender_id: str,
        cell_indices: Iterable[int],
        rgb_features: tuple[tuple[float, float, float] | None, ...],
        rgb_preds: tuple[Prediction | None, ...],
        lidar_preds: tuple[Prediction | None, ...],
        fused_preds: tuple[Prediction | None, ...],
        grid: Grid,
    ) -> list[ReferenceAnchor]:
        del sender_id, cell_indices, rgb_features, rgb_preds, lidar_preds, fused_preds, grid
        return []

    def propagate(
        self,
        classes: tuple[str, ...],
        grid: Grid,
        rgb_features: tuple[tuple[float, float, float] | None, ...],
        rgb_preds: tuple[Prediction | None, ...],
        lidar_preds: tuple[Prediction | None, ...],
        fused_preds: tuple[Prediction | None, ...],
        anchors: tuple[ReferenceAnchor, ...],
    ) -> tuple[tuple[Prediction | None, ...], frozenset[int], dict[str, int]]:
        del classes, grid, rgb_features, rgb_preds, lidar_preds, anchors
        return fused_preds, frozenset(), {"propagated_cells": 0, "blocked_consistency": 0}

    def expected_influence(
        self,
        seed_indices: Iterable[int],
        state: AgentMapState,
    ) -> dict[int, float]:
        del seed_indices, state
        return {}


class NaivePropagator:
    """Ungated global RGB-space propagation baseline (ablation without safety gates)."""

    def __init__(
        self,
        *,
        rgb_radius: float = 0.12,
        rgb_sigma: float = 0.05,
        blend_alpha: float = 0.9,
        propagate_to_peers: bool = False,
        dedup_rgb_radius: float = 0.02,
    ):
        if not isfinite(rgb_radius) or rgb_radius <= 0.0:
            raise ValueError("naive.rgb_radius must be positive")
        if not isfinite(rgb_sigma) or rgb_sigma <= 0.0:
            raise ValueError("naive.rgb_sigma must be positive")
        if not isfinite(blend_alpha) or not (0.0 < blend_alpha <= 1.0):
            raise ValueError("naive.blend_alpha must be in (0, 1]")
        if not isinstance(propagate_to_peers, bool):
            raise ValueError("naive.propagate_to_peers must be a boolean")
        if not isfinite(dedup_rgb_radius) or dedup_rgb_radius < 0.0:
            raise ValueError("naive.dedup_rgb_radius must be nonnegative")
        self.rgb_radius = float(rgb_radius)
        self.rgb_sigma = float(rgb_sigma)
        self.blend_alpha = float(blend_alpha)
        self.propagate_to_peers = propagate_to_peers
        self.dedup_rgb_radius = float(dedup_rgb_radius)
        self._sent_by_sender: dict[str, list[ReferenceAnchor]] = defaultdict(list)

    def extract_anchors(
        self,
        sender_id: str,
        cell_indices: Iterable[int],
        rgb_features: tuple[tuple[float, float, float] | None, ...],
        rgb_preds: tuple[Prediction | None, ...],
        lidar_preds: tuple[Prediction | None, ...],
        fused_preds: tuple[Prediction | None, ...],
        grid: Grid,
    ) -> list[ReferenceAnchor]:
        del rgb_preds
        sent = self._sent_by_sender[sender_id]
        extracted: list[ReferenceAnchor] = []
        for idx in cell_indices:
            rgb_vec = rgb_features[idx]
            fused = fused_preds[idx]
            if rgb_vec is None or lidar_preds[idx] is None or fused is None:
                continue
            if self.dedup_rgb_radius > 0.0 and any(
                a.label == fused.label and _rgb_dist(a.rgb, rgb_vec) <= self.dedup_rgb_radius
                for a in sent
            ):
                continue
            anchor = ReferenceAnchor(
                xy=(idx % grid.width, idx // grid.width),
                rgb=rgb_vec,
                probabilities=fused.probabilities,
                label=fused.label,
                entropy=cell_uncertainty(fused),
                observation_ids=fused.observation_ids,
            )
            sent.append(anchor)
            extracted.append(anchor)
        return extracted

    def propagate(
        self,
        classes: tuple[str, ...],
        grid: Grid,
        rgb_features: tuple[tuple[float, float, float] | None, ...],
        rgb_preds: tuple[Prediction | None, ...],
        lidar_preds: tuple[Prediction | None, ...],
        fused_preds: tuple[Prediction | None, ...],
        anchors: tuple[ReferenceAnchor, ...],
    ) -> tuple[tuple[Prediction | None, ...], frozenset[int], dict[str, int]]:
        del grid
        if not anchors:
            return fused_preds, frozenset(), {"propagated_cells": 0, "blocked_consistency": 0}
        out = list(fused_preds)
        propagated: set[int] = set()
        n_classes = len(classes)
        inv_2sig2 = 0.5 / (self.rgb_sigma ** 2)

        for idx, rgb_vec in enumerate(rgb_features):
            if rgb_vec is None or lidar_preds[idx] is not None or rgb_preds[idx] is None:
                continue
            weights_sum = 0.0
            agg = [0.0] * n_classes
            for anchor in anchors:
                d = _rgb_dist(rgb_vec, anchor.rgb)
                if d > self.rgb_radius:
                    continue
                w = exp(-(d * d) * inv_2sig2)
                weights_sum += w
                for c, p in enumerate(anchor.probabilities):
                    agg[c] += w * p
            if weights_sum <= 0.0:
                continue
            base_pred = rgb_preds[idx]
            assert base_pred is not None
            alpha = self.blend_alpha
            probs = tuple(
                (1.0 - alpha) * base_pred.probabilities[c] + alpha * (agg[c] / weights_sum)
                for c in range(n_classes)
            )
            best_c = max(range(n_classes), key=lambda c: (probs[c], -c))
            out[idx] = Prediction(classes[best_c], probs, base_pred.observation_ids)
            propagated.add(idx)

        return tuple(out), frozenset(propagated), {
            "propagated_cells": len(propagated),
            "blocked_consistency": 0,
        }

    def expected_influence(
        self,
        seed_indices: Iterable[int],
        state: AgentMapState,
    ) -> dict[int, float]:
        rgb_features = state.rgb_features
        if not rgb_features:
            return {}
        own_ground = state.own_ground_preds()
        seed_set = set(seed_indices)
        valid_seeds = [idx for idx in seed_set if rgb_features[idx] is not None and own_ground[idx] is None]
        if not valid_seeds:
            return {}
        prototypes = _cluster_seed_prototypes(valid_seeds, rgb_features)
        if not prototypes:
            return {}

        inv_2sig2 = 0.5 / (self.rgb_sigma ** 2)
        influence: dict[int, float] = {}
        for idx, vec in enumerate(rgb_features):
            if (
                vec is None
                or idx in seed_set
                or own_ground[idx] is not None
                or idx in state.blocked_cells
                or idx in state.propagated_cells
                or state.rgb[idx] is None
            ):
                continue
            best = 0.0
            for proto_rgb, _ in prototypes:
                d = _rgb_dist(vec, proto_rgb)
                if d <= self.rgb_radius:
                    w = self.blend_alpha * exp(-(d * d) * inv_2sig2)
                    if w > best:
                        best = w
            if best > 0.0:
                influence[idx] = best
        return influence


class GatedPropagator:
    """Uncertainty-, locality-, and consistency-gated cross-modal propagation.

    Applies three safety gates without any ground truth:
      1. Source confidence gate: only rover observations with H(P_fused) <= max_anchor_entropy become anchors.
      2. Target need gate: only unvisited cells with H(P_rgb) >= min_target_entropy are updated.
      3. Consistency (anti-alias) gate: if matching anchors disagree below min_consistency, propagation is blocked.
    Optionally restricts propagation to spatially connected visually coherent RGB regions (``connected_only=True``).
    """

    def __init__(
        self,
        *,
        max_anchor_entropy: float = 0.35,
        min_target_entropy: float = 0.40,
        rgb_radius: float = 0.11,
        rgb_sigma: float = 0.05,
        edge_rgb_radius: float = 0.10,
        connected_only: bool = True,
        spatial_sigma_m: float | None = None,
        max_spatial_radius_m: float | None = None,
        min_anchors: int = 2,
        min_consistency: float = 0.80,
        blend_alpha: float = 0.85,
        propagate_to_peers: bool = True,
        dedup_rgb_radius: float = 0.02,
    ):
        if not isfinite(max_anchor_entropy) or not (0.0 <= max_anchor_entropy <= 1.0):
            raise ValueError("gated.max_anchor_entropy must be in [0, 1]")
        if not isfinite(min_target_entropy) or not (0.0 <= min_target_entropy <= 1.0):
            raise ValueError("gated.min_target_entropy must be in [0, 1]")
        if not isfinite(rgb_radius) or rgb_radius <= 0.0:
            raise ValueError("gated.rgb_radius must be positive")
        if not isfinite(rgb_sigma) or rgb_sigma <= 0.0:
            raise ValueError("gated.rgb_sigma must be positive")
        if not isfinite(edge_rgb_radius) or edge_rgb_radius <= 0.0:
            raise ValueError("gated.edge_rgb_radius must be positive")
        if not isinstance(connected_only, bool):
            raise ValueError("gated.connected_only must be a boolean")
        if spatial_sigma_m is not None and (not isfinite(spatial_sigma_m) or spatial_sigma_m <= 0.0):
            raise ValueError("gated.spatial_sigma_m must be null or positive")
        if max_spatial_radius_m is not None and (not isfinite(max_spatial_radius_m) or max_spatial_radius_m <= 0.0):
            raise ValueError("gated.max_spatial_radius_m must be null or positive")
        if type(min_anchors) is not int or min_anchors < 1:
            raise ValueError("gated.min_anchors must be a positive integer")
        if not isfinite(min_consistency) or not (0.5 <= min_consistency <= 1.0):
            raise ValueError("gated.min_consistency must be in [0.5, 1]")
        if not isfinite(blend_alpha) or not (0.0 < blend_alpha <= 1.0):
            raise ValueError("gated.blend_alpha must be in (0, 1]")
        if not isinstance(propagate_to_peers, bool):
            raise ValueError("gated.propagate_to_peers must be a boolean")
        if not isfinite(dedup_rgb_radius) or dedup_rgb_radius < 0.0:
            raise ValueError("gated.dedup_rgb_radius must be nonnegative")

        self.max_anchor_entropy = float(max_anchor_entropy)
        self.min_target_entropy = float(min_target_entropy)
        self.rgb_radius = float(rgb_radius)
        self.rgb_sigma = float(rgb_sigma)
        self.edge_rgb_radius = float(edge_rgb_radius)
        self.connected_only = connected_only
        self.spatial_sigma_m = None if spatial_sigma_m is None else float(spatial_sigma_m)
        self.max_spatial_radius_m = None if max_spatial_radius_m is None else float(max_spatial_radius_m)
        self.min_anchors = min_anchors
        self.min_consistency = float(min_consistency)
        self.blend_alpha = float(blend_alpha)
        self.propagate_to_peers = propagate_to_peers
        self.dedup_rgb_radius = float(dedup_rgb_radius)
        self._sent_by_sender: dict[str, list[ReferenceAnchor]] = defaultdict(list)

    def extract_anchors(
        self,
        sender_id: str,
        cell_indices: Iterable[int],
        rgb_features: tuple[tuple[float, float, float] | None, ...],
        rgb_preds: tuple[Prediction | None, ...],
        lidar_preds: tuple[Prediction | None, ...],
        fused_preds: tuple[Prediction | None, ...],
        grid: Grid,
    ) -> list[ReferenceAnchor]:
        del rgb_preds
        sent = self._sent_by_sender[sender_id]
        extracted: list[ReferenceAnchor] = []
        for idx in cell_indices:
            rgb_vec = rgb_features[idx]
            fused = fused_preds[idx]
            if rgb_vec is None or lidar_preds[idx] is None or fused is None:
                continue
            ent = cell_uncertainty(fused)
            # Gate 1: Source confidence
            if ent > self.max_anchor_entropy:
                continue
            xy = (idx % grid.width, idx // grid.width)
            if self.dedup_rgb_radius > 0.0 and any(
                a.label == fused.label
                and _rgb_dist(a.rgb, rgb_vec) <= self.dedup_rgb_radius
                and (not self.connected_only or _spatial_dist_m(a.xy, xy, grid.cell_size_m) <= 2.0)
                for a in sent
            ):
                continue
            anchor = ReferenceAnchor(
                xy=xy,
                rgb=rgb_vec,
                probabilities=fused.probabilities,
                label=fused.label,
                entropy=ent,
                observation_ids=fused.observation_ids,
            )
            sent.append(anchor)
            extracted.append(anchor)
        return extracted

    def propagate(
        self,
        classes: tuple[str, ...],
        grid: Grid,
        rgb_features: tuple[tuple[float, float, float] | None, ...],
        rgb_preds: tuple[Prediction | None, ...],
        lidar_preds: tuple[Prediction | None, ...],
        fused_preds: tuple[Prediction | None, ...],
        anchors: tuple[ReferenceAnchor, ...],
    ) -> tuple[tuple[Prediction | None, ...], frozenset[int], dict[str, int]]:
        valid_anchors = tuple(a for a in anchors if a.entropy <= self.max_anchor_entropy)
        if not valid_anchors:
            return fused_preds, frozenset(), {"propagated_cells": 0, "blocked_consistency": 0}

        w, h = grid.width, grid.height
        n = w * h
        n_classes = len(classes)
        class_to_idx = {name: i for i, name in enumerate(classes)}
        inv_2rgb2 = 0.5 / (self.rgb_sigma ** 2)
        inv_2sp2 = None if self.spatial_sigma_m is None else 0.5 / (self.spatial_sigma_m ** 2)

        matched = [0] * n
        weights_sum = [0.0] * n
        label_weights = [[0.0] * n_classes for _ in range(n)]
        agg = [[0.0] * n_classes for _ in range(n)]

        if self.connected_only:
            # Anchor-seeded 4-connected BFS: every cell along the path must remain within
            # edge_rgb_radius of the anchor's own RGB, preventing single-linkage chaining.
            max_sp_sq = (
                None
                if self.max_spatial_radius_m is None
                else (self.max_spatial_radius_m / grid.cell_size_m) ** 2
            )
            for anchor in valid_anchors:
                ax, ay = anchor.xy
                a_idx = ay * w + ax
                a_rgb = anchor.rgb
                lbl_i = class_to_idx.get(anchor.label)
                seen = {a_idx}
                queue = deque([a_idx])
                while queue:
                    cur = queue.popleft()
                    cx, cy = cur % w, cur // w
                    for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                        if not (0 <= nx < w and 0 <= ny < h):
                            continue
                        nxt = ny * w + nx
                        if nxt in seen:
                            continue
                        nxt_rgb = rgb_features[nxt]
                        if nxt_rgb is None:
                            continue
                        d_rgb = _rgb_dist(nxt_rgb, a_rgb)
                        if d_rgb > self.edge_rgb_radius:
                            continue
                        dx = nx - ax
                        dy = ny - ay
                        if max_sp_sq is not None and (dx * dx + dy * dy) > max_sp_sq:
                            continue
                        seen.add(nxt)
                        queue.append(nxt)
                        if lidar_preds[nxt] is not None or d_rgb > self.rgb_radius:
                            continue
                        weight = exp(-(d_rgb * d_rgb) * inv_2rgb2)
                        if inv_2sp2 is not None:
                            d_sp = sqrt(dx * dx + dy * dy) * grid.cell_size_m
                            weight *= exp(-(d_sp * d_sp) * inv_2sp2)
                        matched[nxt] += 1
                        weights_sum[nxt] += weight
                        if lbl_i is not None:
                            label_weights[nxt][lbl_i] += weight
                        agg_row = agg[nxt]
                        for c, p in enumerate(anchor.probabilities):
                            agg_row[c] += weight * p
        else:
            for idx, rgb_vec in enumerate(rgb_features):
                if rgb_vec is None or lidar_preds[idx] is not None:
                    continue
                base_pred = rgb_preds[idx]
                if base_pred is None or cell_uncertainty(base_pred) < self.min_target_entropy:
                    continue
                xy = (idx % w, idx // w)
                agg_row = agg[idx]
                lw_row = label_weights[idx]
                for anchor in valid_anchors:
                    d_rgb = _rgb_dist(rgb_vec, anchor.rgb)
                    if d_rgb > self.rgb_radius:
                        continue
                    d_sp = _spatial_dist_m(xy, anchor.xy, grid.cell_size_m)
                    if self.max_spatial_radius_m is not None and d_sp > self.max_spatial_radius_m:
                        continue
                    weight = exp(-(d_rgb * d_rgb) * inv_2rgb2)
                    if inv_2sp2 is not None:
                        weight *= exp(-(d_sp * d_sp) * inv_2sp2)
                    matched[idx] += 1
                    weights_sum[idx] += weight
                    lbl_i = class_to_idx.get(anchor.label)
                    if lbl_i is not None:
                        lw_row[lbl_i] += weight
                    for c, p in enumerate(anchor.probabilities):
                        agg_row[c] += weight * p

        out = list(fused_preds)
        propagated: set[int] = set()
        blocked_consistency = 0

        for idx in range(n):
            if matched[idx] < self.min_anchors or weights_sum[idx] <= 0.0:
                continue
            if lidar_preds[idx] is not None:
                continue
            base_pred = rgb_preds[idx]
            # Gate 2: Target need (only update RGB-uncertain cells)
            if base_pred is None or cell_uncertainty(base_pred) < self.min_target_entropy:
                continue

            ws = weights_sum[idx]
            # Gate 3: Consistency (anti-alias) gate
            consistency = max(label_weights[idx]) / ws
            if consistency < self.min_consistency:
                blocked_consistency += 1
                continue

            alpha_eff = self.blend_alpha * consistency
            agg_row = agg[idx]
            probs = tuple(
                (1.0 - alpha_eff) * base_pred.probabilities[c] + alpha_eff * (agg_row[c] / ws)
                for c in range(n_classes)
            )
            best_c = max(range(n_classes), key=lambda c: (probs[c], -c))
            out[idx] = Prediction(classes[best_c], probs, base_pred.observation_ids)
            propagated.add(idx)

        return tuple(out), frozenset(propagated), {
            "propagated_cells": len(propagated),
            "blocked_consistency": blocked_consistency,
        }

    def expected_influence(
        self,
        seed_indices: Iterable[int],
        state: AgentMapState,
    ) -> dict[int, float]:
        """Estimate downstream propagation weights w_j in (0, 1] strictly from local map state."""
        rgb_features = state.rgb_features
        if not rgb_features:
            return {}
        own_ground = state.own_ground_preds()
        seed_set = set(seed_indices)
        valid_seeds = [
            idx
            for idx in seed_set
            if rgb_features[idx] is not None
            and own_ground[idx] is None
            and idx not in state.blocked_cells
            and idx not in state.propagated_cells
        ]
        if len(valid_seeds) < self.min_anchors:
            return {}

        prototypes = [
            (proto_rgb, members)
            for proto_rgb, members in _cluster_seed_prototypes(valid_seeds, rgb_features)
            if len(members) >= self.min_anchors
        ]
        if not prototypes:
            return {}

        grid = state.grid
        w, h = grid.width, grid.height
        inv_2rgb2 = 0.5 / (self.rgb_sigma ** 2)
        inv_2sp2 = None if self.spatial_sigma_m is None else 0.5 / (self.spatial_sigma_m ** 2)
        max_sp_sq = (
            None
            if self.max_spatial_radius_m is None
            else (self.max_spatial_radius_m / grid.cell_size_m) ** 2
        )
        blocked = state.blocked_cells
        propagated = state.propagated_cells
        influence: dict[int, float] = {}

        if self.connected_only:
            for proto_rgb, members in prototypes:
                seen = set(members)
                queue = deque((m, m % w, m // w) for m in members)
                while queue:
                    cur, ox, oy = queue.popleft()
                    cx, cy = cur % w, cur // w
                    for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                        if not (0 <= nx < w and 0 <= ny < h):
                            continue
                        nxt = ny * w + nx
                        if nxt in seen:
                            continue
                        nxt_rgb = rgb_features[nxt]
                        if nxt_rgb is None:
                            continue
                        d_rgb = _rgb_dist(nxt_rgb, proto_rgb)
                        if d_rgb > self.edge_rgb_radius:
                            continue
                        dx = nx - ox
                        dy = ny - oy
                        if max_sp_sq is not None and (dx * dx + dy * dy) > max_sp_sq:
                            continue
                        seen.add(nxt)
                        queue.append((nxt, ox, oy))
                        if (
                            nxt in seed_set
                            or own_ground[nxt] is not None
                            or nxt in blocked
                            or nxt in propagated
                            or d_rgb > self.rgb_radius
                        ):
                            continue
                        base_pred = state.rgb[nxt]
                        if base_pred is None or cell_uncertainty(base_pred) < self.min_target_entropy:
                            continue
                        weight = self.blend_alpha * exp(-(d_rgb * d_rgb) * inv_2rgb2)
                        if inv_2sp2 is not None:
                            d_sp = sqrt(dx * dx + dy * dy) * grid.cell_size_m
                            weight *= exp(-(d_sp * d_sp) * inv_2sp2)
                        if weight > influence.get(nxt, 0.0):
                            influence[nxt] = weight
        else:
            for idx, vec in enumerate(rgb_features):
                if (
                    vec is None
                    or idx in seed_set
                    or own_ground[idx] is not None
                    or idx in blocked
                    or idx in propagated
                ):
                    continue
                base_pred = state.rgb[idx]
                if base_pred is None or cell_uncertainty(base_pred) < self.min_target_entropy:
                    continue
                xy = (idx % w, idx // w)
                best = 0.0
                for proto_rgb, members in prototypes:
                    d_rgb = _rgb_dist(vec, proto_rgb)
                    if d_rgb > self.rgb_radius:
                        continue
                    if max_sp_sq is not None or inv_2sp2 is not None:
                        min_d2 = min((xy[0] - (m % w)) ** 2 + (xy[1] - (m // w)) ** 2 for m in members)
                        if max_sp_sq is not None and min_d2 > max_sp_sq:
                            continue
                    weight = self.blend_alpha * exp(-(d_rgb * d_rgb) * inv_2rgb2)
                    if inv_2sp2 is not None:
                        d_sp = sqrt(min_d2) * grid.cell_size_m
                        weight *= exp(-(d_sp * d_sp) * inv_2sp2)
                    if weight > best:
                        best = weight
                if best > 0.0:
                    influence[idx] = best

        return influence

