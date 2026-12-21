"""Receding-horizon UCT Monte Carlo Tree Search (IPP-MCTS) planner for UGV and UAV routing."""

from __future__ import annotations

from math import isclose, isfinite, log, sqrt
from random import Random

from phdsim.core.grid import Cell
from phdsim.core.randomness import keyed_rng
from phdsim.decision.types import (
    AgentMapState,
    PlannedAssignment,
    RoverState,
    ScoredCandidate,
    transition_cost,
)


_OBJECTIVES = ("rate", "total")
_SELECTION_MODES = ("best", "mean", "visits")


class _MCTSNode:
    """Mutable search-tree node tracking exact probabilistic submodular residual coverage."""

    __slots__ = (
        "position",
        "altitude_m",
        "tick",
        "energy_reserved",
        "energy_spent",
        "residual",
        "total_gain",
        "depth",
        "used",
        "first_assignment",
        "parent",
        "children",
        "untried",
        "visits",
        "value_sum",
        "best_value",
    )

    def __init__(
        self,
        *,
        position: Cell,
        altitude_m: float,
        tick: int,
        energy_reserved: float,
        energy_spent: float,
        residual: dict[int, float],
        total_gain: float,
        depth: int,
        used: frozenset[int],
        first_assignment: PlannedAssignment | None,
        parent: _MCTSNode | None,
    ):
        self.position = position
        self.altitude_m = altitude_m
        self.tick = tick
        self.energy_reserved = energy_reserved
        self.energy_spent = energy_spent
        self.residual = residual
        self.total_gain = total_gain
        self.depth = depth
        self.used = used
        self.first_assignment = first_assignment
        self.parent = parent
        self.children: list[_MCTSNode] = []
        self.untried: list[tuple[int, float, int, float, float, object]] | None = None
        self.visits: int = 0
        self.value_sum: float = 0.0
        self.best_value: float = 0.0


def _update_residual(
    parent_residual: dict[int, float],
    item: ScoredCandidate,
) -> dict[int, float]:
    """Update exact probabilistic submodular residual r_j(S u {s}) = r_j(S) * (1 - alpha_{s->j})."""
    child_residual = dict(parent_residual)
    for cell_idx in item.candidate.cell_indices:
        child_residual[cell_idx] = 0.0
    if item.cell_coverage is not None:
        for cell_idx, alpha in item.cell_coverage.items():
            if alpha >= 1.0:
                child_residual[cell_idx] = 0.0
            elif alpha > 0.0:
                prev = child_residual.get(cell_idx, 1.0)
                if prev > 0.0:
                    child_residual[cell_idx] = prev * (1.0 - alpha)
    return child_residual


def _marginal_gain(residual: dict[int, float], item: ScoredCandidate) -> float:
    if not residual:
        return item.score
    return sum(residual.get(cell_idx, 1.0) * val for cell_idx, val in item.cell_scores.items())


class MCTSPlanner:
    """Receding-horizon UCT Monte Carlo Tree Search planner for budgeted informative path planning.

    Operates on the exact same ``ScoredCandidate`` inputs and probabilistic submodular
    coverage objective as ``RecedingHorizonBeamPlanner``, enabling apples-to-apples
    comparison against myopic greedy and deterministic beam search.
    """

    def __init__(
        self,
        *,
        horizon: int = 4,
        iterations: int = 80,
        exploration_c: float = 1.4,
        max_branching: int = 10,
        rollout_epsilon: float = 0.2,
        min_site_gain: float = 0.0,
        discount: float = 1.0,
        objective: str = "rate",
        selection_mode: str = "best",
        seed: int = 0,
    ):
        if type(horizon) is not int or horizon < 1:
            raise ValueError("mcts.horizon must be a positive integer")
        if type(iterations) is not int or iterations < 1:
            raise ValueError("mcts.iterations must be a positive integer")
        if not isfinite(exploration_c) or exploration_c < 0.0:
            raise ValueError("mcts.exploration_c must be finite and nonnegative")
        if type(max_branching) is not int or max_branching < 1:
            raise ValueError("mcts.max_branching must be a positive integer")
        if not isfinite(rollout_epsilon) or not (0.0 <= rollout_epsilon <= 1.0):
            raise ValueError("mcts.rollout_epsilon must be in [0, 1]")
        if not isfinite(min_site_gain) or min_site_gain < 0.0:
            raise ValueError("mcts.min_site_gain must be finite and nonnegative")
        if not isfinite(discount) or not (0.0 < discount <= 1.0):
            raise ValueError("mcts.discount must be in (0, 1]")
        if objective not in _OBJECTIVES:
            raise ValueError(f"mcts.objective must be one of {_OBJECTIVES}")
        if selection_mode not in _SELECTION_MODES:
            raise ValueError(f"mcts.selection_mode must be one of {_SELECTION_MODES}")
        if type(seed) is not int:
            raise ValueError("mcts.seed must be an integer")

        self.horizon = horizon
        self.iterations = iterations
        self.exploration_c = float(exploration_c)
        self.max_branching = max_branching
        self.rollout_epsilon = float(rollout_epsilon)
        self.min_site_gain = float(min_site_gain)
        self.discount = float(discount)
        self.objective = objective
        self.selection_mode = selection_mode
        self.seed = seed

    def _route_value(self, total_gain: float, elapsed_ticks: int) -> float:
        if elapsed_ticks <= 0:
            return 0.0
        if self.objective == "total":
            return total_gain
        return total_gain / elapsed_ticks

    def _feasible_actions(
        self,
        rover: RoverState,
        viable: tuple[ScoredCandidate, ...],
        cell_size_m: float,
        position: Cell,
        altitude_m: float,
        cur_tick: int,
        energy_reserved: float,
        residual: dict[int, float],
        used: frozenset[int],
    ) -> list[tuple[int, float, int, float, float, object]]:
        """Return up to max_branching top rate-ranked feasible actions from the given state."""
        robot = rover.robot
        ranked: list[tuple[float, int, float, int, float, float, object]] = []
        for idx, item in enumerate(viable):
            if idx in used:
                continue
            marginal = _marginal_gain(residual, item)
            if marginal <= 0.0 or marginal < self.min_site_gain:
                continue
            cand = item.candidate
            metres, travel_ticks, move_energy, transit = transition_cost(
                rover, position, altitude_m, cand.site.xy, cand.standoff_m, cell_size_m,
            )
            charge = move_energy + robot.capture_energy
            arrival = cur_tick + travel_ticks
            finish = arrival + robot.capture_ticks
            committed = energy_reserved + charge
            if finish > rover.deadline:
                continue
            if committed > robot.energy_budget and not isclose(committed, robot.energy_budget, rel_tol=1e-12):
                continue
            dt = finish - cur_tick
            priority = marginal / dt if dt > 0 else 0.0
            ranked.append((priority, idx, marginal, travel_ticks, metres, move_energy, transit))

        ranked.sort(key=lambda r: (r[0], -r[5], -r[1]), reverse=True)
        # Keep top max_branching actions; pop from tail during expansion so best is tried first.
        top = ranked[: self.max_branching]
        return [(idx, marginal, travel_ticks, metres, move_energy, transit) for _, idx, marginal, travel_ticks, metres, move_energy, transit in reversed(top)]

    def _rollout(
        self,
        node: _MCTSNode,
        root_tick: int,
        rover: RoverState,
        viable: tuple[ScoredCandidate, ...],
        cell_size_m: float,
        rng: Random,
    ) -> float:
        robot = rover.robot
        pos = node.position
        alt = node.altitude_m
        cur_tick = node.tick
        energy_res = node.energy_reserved
        total_gain = node.total_gain
        residual = node.residual
        used = set(node.used)
        best_val = self._route_value(total_gain, cur_tick - root_tick)

        for depth in range(node.depth + 1, self.horizon + 1):
            actions = self._feasible_actions(
                rover, viable, cell_size_m, pos, alt, cur_tick, energy_res, residual, frozenset(used),
            )
            if not actions:
                break
            # actions are ordered worst -> best (so actions[-1] is the greedy choice).
            if len(actions) > 1 and self.rollout_epsilon > 0.0 and rng.random() < self.rollout_epsilon:
                chosen = actions[rng.randrange(len(actions))]
            else:
                chosen = actions[-1]

            idx, marginal, travel_ticks, _metres, move_energy, _transit = chosen
            item = viable[idx]
            cand = item.candidate
            charge = move_energy + robot.capture_energy
            cur_tick = cur_tick + travel_ticks + robot.capture_ticks
            energy_res += charge
            weight = self.discount ** (depth - 1)
            total_gain += weight * marginal
            val = self._route_value(total_gain, cur_tick - root_tick)
            if val > best_val:
                best_val = val
            if depth < self.horizon:
                residual = _update_residual(residual, item)
                used.add(idx)
                pos = cand.site.xy
                alt = cand.standoff_m

        return best_val

    def select(
        self,
        tick: int,
        rover: RoverState,
        scored: tuple[ScoredCandidate, ...],
        state: AgentMapState,
    ) -> PlannedAssignment | None:
        viable = tuple(item for item in scored if item.score > 0.0 and item.score >= self.min_site_gain)
        if not viable:
            return None

        robot = rover.robot
        cell_size_m = state.plot.cell_size_m
        rng = keyed_rng(self.seed, "mcts_planner", robot.agent_id, tick, rover.position)

        root = _MCTSNode(
            position=rover.position,
            altitude_m=rover.altitude_m,
            tick=tick,
            energy_reserved=rover.energy_reserved,
            energy_spent=0.0,
            residual={},
            total_gain=0.0,
            depth=0,
            used=frozenset(),
            first_assignment=None,
            parent=None,
        )
        root.untried = self._feasible_actions(
            rover, viable, cell_size_m, root.position, root.altitude_m,
            root.tick, root.energy_reserved, root.residual, root.used,
        )
        if not root.untried:
            return None

        best_global_val = 0.0
        best_global_first: PlannedAssignment | None = None

        for _ in range(self.iterations):
            # 1. Selection via scale-normalized UCT
            node = root
            while node.depth < self.horizon:
                if node.untried is None:
                    node.untried = self._feasible_actions(
                        rover, viable, cell_size_m, node.position, node.altitude_m,
                        node.tick, node.energy_reserved, node.residual, node.used,
                    )
                if node.untried or not node.children:
                    break
                scale = max(best_global_val, 1e-6)
                log_parent = log(max(node.visits, 1))
                c_scaled = self.exploration_c * scale
                node = max(
                    node.children,
                    key=lambda ch: (
                        (ch.value_sum / ch.visits) + c_scaled * sqrt(log_parent / ch.visits)
                        if ch.visits > 0
                        else float("inf")
                    ),
                )

            # 2. Expansion
            if node.depth < self.horizon and node.untried:
                idx, marginal, travel_ticks, metres, move_energy, transit = node.untried.pop()
                item = viable[idx]
                cand = item.candidate
                charge = move_energy + robot.capture_energy
                arrival = node.tick + travel_ticks
                finish = arrival + robot.capture_ticks
                depth = node.depth + 1
                weight = self.discount ** (depth - 1)
                total_gain = node.total_gain + weight * marginal
                energy_spent = node.energy_spent + charge
                if node.first_assignment is None:
                    first = PlannedAssignment(
                        agent_id=robot.agent_id,
                        role=rover.role,
                        origin_xy=rover.position,
                        origin_altitude_m=rover.altitude_m,
                        site=cand.site,
                        standoff_m=cand.standoff_m,
                        nominal_footprint_wh=cand.nominal_footprint_wh,
                        start_tick=tick,
                        arrival_tick=arrival,
                        finish_tick=finish,
                        travel_m=metres,
                        move_energy=move_energy,
                        capture_energy=robot.capture_energy,
                        transit=transit,
                    )
                else:
                    first = node.first_assignment

                child_residual = _update_residual(node.residual, item) if depth < self.horizon else node.residual
                child = _MCTSNode(
                    position=cand.site.xy,
                    altitude_m=cand.standoff_m,
                    tick=finish,
                    energy_reserved=node.energy_reserved + charge,
                    energy_spent=energy_spent,
                    residual=child_residual,
                    total_gain=total_gain,
                    depth=depth,
                    used=node.used | {idx},
                    first_assignment=first,
                    parent=node,
                )
                node.children.append(child)
                node = child

            # 3. Simulation (Rollout)
            rollout_val = self._rollout(node, tick, rover, viable, cell_size_m, rng)
            if node.first_assignment is not None and rollout_val > best_global_val:
                best_global_val = rollout_val
                best_global_first = node.first_assignment

            # 4. Backpropagation
            cur: _MCTSNode | None = node
            while cur is not None:
                cur.visits += 1
                cur.value_sum += rollout_val
                if rollout_val > cur.best_value:
                    cur.best_value = rollout_val
                cur = cur.parent

        if not root.children:
            return best_global_first

        if self.selection_mode == "best":
            chosen_child = max(
                root.children,
                key=lambda ch: (ch.best_value, ch.value_sum / max(ch.visits, 1), -ch.energy_spent),
            )
        elif self.selection_mode == "mean":
            chosen_child = max(
                root.children,
                key=lambda ch: (ch.value_sum / max(ch.visits, 1), ch.visits, -ch.energy_spent),
            )
        else:
            chosen_child = max(
                root.children,
                key=lambda ch: (ch.visits, ch.value_sum / max(ch.visits, 1), -ch.energy_spent),
            )
        return chosen_child.first_assignment
