"""Candidate site samplers controlling search radius, stride, altitude, and scan budget."""

from __future__ import annotations

from collections.abc import Callable
from math import isclose, isfinite

from phdsim.core.grid import Cell
from phdsim.core.randomness import keyed_rng
from phdsim.decision.acquisition.semantic import footprint_indices
from phdsim.decision.types import (
    ROVER_SENSOR_HEIGHT_M,
    AgentMapState,
    CandidateSite,
    RoverState,
    ScoredCandidate,
    transition_cost,
)
from phdsim.planning.coverage_sweep import CaptureSite, Plot, regular_sites
from phdsim.sensors.semantic_terrain import CapturePose, footprint_bounds, nadir_footprint_side


DEFAULT_UAV_ALTITUDES_M: tuple[float, ...] = (6.0, 2.0)


def _validate_altitudes(altitudes_m: tuple[float, ...] | list[float] | None, name: str) -> tuple[float, ...] | None:
    if altitudes_m is None:
        return None
    if not isinstance(altitudes_m, (tuple, list)) or not altitudes_m:
        raise ValueError(f"{name}.altitudes_m must be null or a nonempty list of positive numbers")
    parsed: list[float] = []
    for val in altitudes_m:
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not isfinite(val) or val <= 0.0:
            raise ValueError(f"{name}.altitudes_m entries must be positive finite numbers")
        parsed.append(float(val))
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"{name}.altitudes_m must contain distinct altitudes")
    return tuple(parsed)


def _site_at(plot: Plot, xy: Cell, footprint_wh: Cell, standoff_m: float = ROVER_SENSOR_HEIGHT_M) -> CandidateSite:
    rect, _ = footprint_bounds(
        plot.width,
        plot.height,
        CapturePose(xy[0], xy[1], standoff_m),
        footprint_wh,
    )
    site = CaptureSite(xy, rect)
    return CandidateSite(
        site=site,
        cell_indices=footprint_indices(rect, plot.width),
        standoff_m=standoff_m,
        nominal_footprint_wh=footprint_wh,
    )


def _axis_centers(length: int, span: int, stride: int) -> tuple[int, ...]:
    if length <= span:
        return (length // 2,)
    start = min(span // 2, length - 1)
    end = max(start, length - 1 - span // 2)
    coords = list(range(start, end + 1, stride))
    if not coords or coords[-1] < end:
        coords.append(end)
    return tuple(dict.fromkeys(coords))


def _lattice_candidates(
    plot: Plot,
    footprint_wh: Cell,
    stride: int | None,
    *,
    standoff_m: float = ROVER_SENSOR_HEIGHT_M,
) -> tuple[CandidateSite, ...]:
    if stride is None:
        return tuple(
            CandidateSite(
                site=site,
                cell_indices=footprint_indices(site.footprint, plot.width),
                standoff_m=standoff_m,
                nominal_footprint_wh=footprint_wh,
            )
            for site in regular_sites(plot, footprint_wh)
        )
    xs = _axis_centers(plot.width, footprint_wh[0], stride)
    ys = _axis_centers(plot.height, footprint_wh[1], stride)
    seen: set[CaptureSite] = set()
    candidates: list[CandidateSite] = []
    for y in ys:
        for x in xs:
            cand = _site_at(plot, (x, y), footprint_wh, standoff_m=standoff_m)
            if cand.site not in seen:
                seen.add(cand.site)
                candidates.append(cand)
    return tuple(candidates)


def _uav_footprint_for(plot: Plot, altitude_m: float, fov_deg: float) -> Cell:
    side = nadir_footprint_side(altitude_m, fov_deg, plot.cell_size_m)
    return (side, side)


def _is_feasible(
    agent: RoverState,
    plot: Plot,
    cand: CandidateSite,
    tick: int,
    max_radius_m: float | None,
) -> tuple[bool, float]:
    metres, travel_ticks, move_energy, _ = transition_cost(
        agent,
        agent.position,
        agent.altitude_m,
        cand.site.xy,
        cand.standoff_m,
        plot.cell_size_m,
    )
    if max_radius_m is not None and metres > max_radius_m and not isclose(metres, max_radius_m, rel_tol=1e-12):
        return False, metres
    finish = tick + travel_ticks + agent.robot.capture_ticks
    if finish > agent.deadline:
        return False, metres
    charge = move_energy + agent.robot.capture_energy
    committed = agent.energy_reserved + charge
    if committed > agent.robot.energy_budget and not isclose(committed, agent.robot.energy_budget, rel_tol=1e-12):
        return False, metres
    return True, metres


def _is_actionable(
    agent: RoverState,
    cand: CandidateSite,
    state: AgentMapState,
    min_uav_alt: float,
) -> bool:
    if agent.role == "ugv":
        if cand.site in state.visited_sites:
            return False
        own_ground = state.own_ground_preds()
        for idx in cand.cell_indices:
            if (
                idx not in state.blocked_cells
                and idx not in state.propagated_cells
                and state.rgb[idx] is not None
                and own_ground[idx] is None
            ):
                return True
        return False

    detail = min(1.0, min_uav_alt / cand.standoff_m)
    aerial_detail = state.aerial_detail
    has_detail = len(aerial_detail) == len(state.fused)
    for idx in cand.cell_indices:
        cur = aerial_detail[idx] if has_detail else (detail if state.rgb[idx] is not None else 0.0)
        if detail - cur > 1e-9:
            return True
    return False


class RegularGridSampler:
    """Regular lattice sampler for UGV or multi-altitude UAV."""

    def __init__(
        self,
        footprint_wh: Cell,
        *,
        stride: int | None = None,
        max_radius_m: float | None = None,
        max_candidates: int | None = None,
        altitudes_m: tuple[float, ...] | list[float] | None = None,
    ):
        if stride is not None and (type(stride) is not int or stride < 1):
            raise ValueError("regular_grid.stride must be null or a positive integer")
        if max_radius_m is not None and (not isfinite(max_radius_m) or max_radius_m <= 0.0):
            raise ValueError("regular_grid.max_radius_m must be null or positive")
        if max_candidates is not None and (type(max_candidates) is not int or max_candidates < 1):
            raise ValueError("regular_grid.max_candidates must be null or a positive integer")
        self.footprint_wh = footprint_wh
        self.stride = stride
        self.max_radius_m = max_radius_m
        self.max_candidates = max_candidates
        self.altitudes_m = _validate_altitudes(altitudes_m, "regular_grid")
        self._cache_key: tuple | None = None
        self._cached_sites: tuple[CandidateSite, ...] = ()

    def _sites_for(self, agent: RoverState, plot: Plot) -> tuple[CandidateSite, ...]:
        key = (plot, agent.role, agent.fov_deg if agent.role == "uav" else None)
        if self._cache_key != key:
            self._cache_key = key
            if agent.role == "ugv":
                self._cached_sites = _lattice_candidates(plot, self.footprint_wh, self.stride)
            else:
                alts = self.altitudes_m or DEFAULT_UAV_ALTITUDES_M
                sites: list[CandidateSite] = []
                for alt in alts:
                    fp = _uav_footprint_for(plot, alt, agent.fov_deg)
                    sites.extend(_lattice_candidates(plot, fp, self.stride, standoff_m=alt))
                self._cached_sites = tuple(sites)
        return self._cached_sites

    def sample(
        self,
        rover: RoverState,
        state: AgentMapState,
        tick: int,
        *,
        evaluator: Callable[[CandidateSite], ScoredCandidate] | None = None,
    ) -> tuple[CandidateSite, ...]:
        del evaluator
        alts = self.altitudes_m or DEFAULT_UAV_ALTITUDES_M
        min_alt = min(alts)
        feasible: list[tuple[float, float, Cell, CandidateSite]] = []
        for cand in self._sites_for(rover, state.plot):
            if not _is_actionable(rover, cand, state, min_alt):
                continue
            ok, metres = _is_feasible(rover, state.plot, cand, tick, self.max_radius_m)
            if ok:
                feasible.append((metres, -cand.standoff_m, cand.site.xy, cand))
        if self.max_candidates is not None and len(feasible) > self.max_candidates:
            feasible.sort(key=lambda item: (item[0], item[1], item[2]))
            feasible = feasible[: self.max_candidates]
        return tuple(item[3] for item in feasible)


class LocalPlusRandomSampler:
    """Combine nearest sites within a local radius with random global exploration."""

    def __init__(
        self,
        footprint_wh: Cell,
        *,
        stride: int = 3,
        max_radius_m: float = 5.0,
        n_nearest: int = 6,
        n_random: int = 4,
        max_candidates: int | None = None,
        seed: int = 0,
        altitudes_m: tuple[float, ...] | list[float] | None = None,
    ):
        if type(stride) is not int or stride < 1:
            raise ValueError("local_plus_random.stride must be a positive integer")
        if not isfinite(max_radius_m) or max_radius_m <= 0.0:
            raise ValueError("local_plus_random.max_radius_m must be positive")
        if type(n_nearest) is not int or n_nearest < 0:
            raise ValueError("local_plus_random.n_nearest must be a nonnegative integer")
        if type(n_random) is not int or n_random < 0:
            raise ValueError("local_plus_random.n_random must be a nonnegative integer")
        if n_nearest == 0 and n_random == 0:
            raise ValueError("local_plus_random requires n_nearest + n_random > 0")
        if max_candidates is not None and (type(max_candidates) is not int or max_candidates < 1):
            raise ValueError("local_plus_random.max_candidates must be null or a positive integer")
        if type(seed) is not int:
            raise ValueError("local_plus_random.seed must be an integer")
        self.footprint_wh = footprint_wh
        self.stride = stride
        self.max_radius_m = float(max_radius_m)
        self.n_nearest = n_nearest
        self.n_random = n_random
        self.max_candidates = max_candidates
        self.seed = seed
        self.altitudes_m = _validate_altitudes(altitudes_m, "local_plus_random")
        self._cache_key: tuple | None = None
        self._cached_sites: tuple[CandidateSite, ...] = ()

    def _sites_for(self, agent: RoverState, plot: Plot) -> tuple[CandidateSite, ...]:
        key = (plot, agent.role, agent.fov_deg if agent.role == "uav" else None)
        if self._cache_key != key:
            self._cache_key = key
            if agent.role == "ugv":
                self._cached_sites = _lattice_candidates(plot, self.footprint_wh, self.stride)
            else:
                alts = self.altitudes_m or DEFAULT_UAV_ALTITUDES_M
                sites: list[CandidateSite] = []
                for alt in alts:
                    fp = _uav_footprint_for(plot, alt, agent.fov_deg)
                    sites.extend(_lattice_candidates(plot, fp, self.stride, standoff_m=alt))
                self._cached_sites = tuple(sites)
        return self._cached_sites

    def sample(
        self,
        rover: RoverState,
        state: AgentMapState,
        tick: int,
        *,
        evaluator: Callable[[CandidateSite], ScoredCandidate] | None = None,
    ) -> tuple[CandidateSite, ...]:
        del evaluator
        alts = self.altitudes_m or DEFAULT_UAV_ALTITUDES_M
        min_alt = min(alts)
        local: list[tuple[float, float, Cell, CandidateSite]] = []
        distant: list[CandidateSite] = []
        for cand in self._sites_for(rover, state.plot):
            if not _is_actionable(rover, cand, state, min_alt):
                continue
            ok, metres = _is_feasible(rover, state.plot, cand, tick, max_radius_m=None)
            if not ok:
                continue
            if metres <= self.max_radius_m or isclose(metres, self.max_radius_m, rel_tol=1e-12):
                local.append((metres, -cand.standoff_m, cand.site.xy, cand))
            else:
                distant.append(cand)

        local.sort(key=lambda item: (item[0], item[1], item[2]))
        chosen = [item[3] for item in local[: self.n_nearest]]
        overflow_local = [item[3] for item in local[self.n_nearest :]]
        random_pool = distant + overflow_local
        if self.n_random > 0 and random_pool:
            rng = keyed_rng(self.seed, "local-plus-random", rover.robot.agent_id, tick)
            take = min(self.n_random, len(random_pool))
            chosen.extend(rng.sample(random_pool, take))

        if self.max_candidates is not None and len(chosen) > self.max_candidates:
            chosen = chosen[: self.max_candidates]
        return tuple(chosen)


class CoarseToFineSampler:
    """Two-stage sampler: coarse screening followed by fine refinement around top hotspots."""

    def __init__(
        self,
        footprint_wh: Cell,
        *,
        coarse_stride: int = 6,
        fine_stride: int = 2,
        top_regions: int = 2,
        fine_radius_cells: int = 3,
        scan_budget: int = 16,
        max_radius_m: float | None = None,
        altitudes_m: tuple[float, ...] | list[float] | None = None,
    ):
        if type(coarse_stride) is not int or coarse_stride < 1:
            raise ValueError("coarse_to_fine.coarse_stride must be a positive integer")
        if type(fine_stride) is not int or fine_stride < 1:
            raise ValueError("coarse_to_fine.fine_stride must be a positive integer")
        if type(top_regions) is not int or top_regions < 1:
            raise ValueError("coarse_to_fine.top_regions must be a positive integer")
        if type(fine_radius_cells) is not int or fine_radius_cells < 1:
            raise ValueError("coarse_to_fine.fine_radius_cells must be a positive integer")
        if type(scan_budget) is not int or scan_budget < 1:
            raise ValueError("coarse_to_fine.scan_budget must be a positive integer")
        if max_radius_m is not None and (not isfinite(max_radius_m) or max_radius_m <= 0.0):
            raise ValueError("coarse_to_fine.max_radius_m must be null or positive")
        self.footprint_wh = footprint_wh
        self.coarse_stride = coarse_stride
        self.fine_stride = fine_stride
        self.top_regions = top_regions
        self.fine_radius_cells = fine_radius_cells
        self.scan_budget = scan_budget
        self.max_radius_m = max_radius_m
        self.altitudes_m = _validate_altitudes(altitudes_m, "coarse_to_fine")
        self._cache_key: tuple | None = None
        self._cached_coarse: tuple[CandidateSite, ...] = ()

    def _coarse_for(self, agent: RoverState, plot: Plot) -> tuple[CandidateSite, ...]:
        key = (plot, agent.role, agent.fov_deg if agent.role == "uav" else None)
        if self._cache_key != key:
            self._cache_key = key
            if agent.role == "ugv":
                self._cached_coarse = _lattice_candidates(plot, self.footprint_wh, self.coarse_stride)
            else:
                alts = self.altitudes_m or DEFAULT_UAV_ALTITUDES_M
                sites: list[CandidateSite] = []
                for alt in sorted(alts, reverse=True):
                    fp = _uav_footprint_for(plot, alt, agent.fov_deg)
                    stride = None if alt == max(alts) else self.coarse_stride
                    sites.extend(_lattice_candidates(plot, fp, stride, standoff_m=alt))
                self._cached_coarse = tuple(sites)
        return self._cached_coarse

    def sample(
        self,
        rover: RoverState,
        state: AgentMapState,
        tick: int,
        *,
        evaluator: Callable[[CandidateSite], ScoredCandidate] | None = None,
    ) -> tuple[CandidateSite, ...]:
        alts = self.altitudes_m or DEFAULT_UAV_ALTITUDES_M
        min_alt = min(alts)
        coarse_feasible: list[tuple[float, float, Cell, CandidateSite]] = []
        for cand in self._coarse_for(rover, state.plot):
            if not _is_actionable(rover, cand, state, min_alt):
                continue
            ok, metres = _is_feasible(rover, state.plot, cand, tick, self.max_radius_m)
            if ok:
                coarse_feasible.append((metres, -cand.standoff_m, cand.site.xy, cand))
        if not coarse_feasible:
            return ()

        coarse_cap = min(len(coarse_feasible), max(self.top_regions, self.scan_budget // 2))
        if len(coarse_feasible) > coarse_cap:
            coarse_feasible.sort(key=lambda item: (item[0], item[1], item[2]))
            coarse_feasible = coarse_feasible[:coarse_cap]

        coarse_sites = [item[3] for item in coarse_feasible]
        if evaluator is None or len(coarse_sites) >= self.scan_budget:
            return tuple(coarse_sites[: self.scan_budget])

        scored_coarse = [evaluator(cand) for cand in coarse_sites]
        scored_coarse.sort(key=lambda sc: (sc.score, -sc.candidate.standoff_m), reverse=True)
        seeds = [sc.candidate for sc in scored_coarse[: self.top_regions] if sc.score > 0.0]
        if not seeds:
            seeds = [sc.candidate for sc in scored_coarse[: self.top_regions]]

        selected: list[CandidateSite] = list(coarse_sites)
        seen: set[tuple[CaptureSite, float]] = {(c.site, c.standoff_m) for c in selected}
        width, height = state.plot.width, state.plot.height
        offsets = range(-self.fine_radius_cells, self.fine_radius_cells + 1, self.fine_stride)
        fine_alt = ROVER_SENSOR_HEIGHT_M if rover.role == "ugv" else min_alt
        fine_fp = self.footprint_wh if rover.role == "ugv" else _uav_footprint_for(state.plot, fine_alt, rover.fov_deg)

        for center in seeds:
            cx, cy = center.site.xy
            for dy in offsets:
                for dx in offsets:
                    if len(selected) >= self.scan_budget:
                        return tuple(selected)
                    nx, ny = cx + dx, cy + dy
                    if not (0 <= nx < width and 0 <= ny < height):
                        continue
                    cand = _site_at(state.plot, (nx, ny), fine_fp, standoff_m=fine_alt)
                    key = (cand.site, cand.standoff_m)
                    if key in seen or not _is_actionable(rover, cand, state, min_alt):
                        continue
                    ok, _ = _is_feasible(rover, state.plot, cand, tick, self.max_radius_m)
                    if ok:
                        seen.add(key)
                        selected.append(cand)
        return tuple(selected)
