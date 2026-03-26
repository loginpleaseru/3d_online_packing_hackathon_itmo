from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from hackathon.packing_core import (
    ItemInstance,
    Orientation,
    PalletSpec,
    Placement,
    can_place,
    expand_item_specs,
    legal_orientations,
    parse_request,
    placements_to_response,
    score_signature,
)
from hackathon.validator import evaluate_solution


@dataclass(frozen=True)
class SolverConfig:
    time_limit_s: float = 8.0
    beam_width: int = 6
    topk_items: int = 4
    topk_moves: int = 12
    fragile_as_hard: bool = True


@dataclass(frozen=True)
class SearchState:
    placed: Tuple[Placement, ...]
    remaining: Tuple[ItemInstance, ...]
    total_weight_kg: float
    placed_volume_mm3: int
    fitness: float

    @property
    def placed_count(self) -> int:
        return len(self.placed)


@dataclass
class SolveResult:
    response: Dict[str, Any]
    validation: Dict[str, Any]
    metrics: Dict[str, float]
    complete: bool
    nodes_expanded: int
    elapsed_ms: int


@dataclass(frozen=True)
class ColumnPlan:
    items: Tuple[Tuple[ItemInstance, Orientation], ...]
    base_dims: Tuple[int, int]
    total_height_mm: int
    total_weight_kg: float
    total_volume_mm3: int


class SinglePalletSolver:
    def __init__(self, config: Optional[SolverConfig] = None):
        self.config = config or SolverConfig()
        self._start_time = 0.0
        self._nodes_expanded = 0
        self._total_items = 0
        self._pallet: Optional[PalletSpec] = None

    def solve(self, request: Dict[str, Any]) -> SolveResult:
        task_id, pallet, item_specs = parse_request(request)
        items = tuple(self._sort_initial_items(expand_item_specs(item_specs)))
        self._start_time = time.perf_counter()
        self._nodes_expanded = 0
        self._total_items = len(items)
        self._pallet = pallet

        initial_state = SearchState(
            placed=tuple(),
            remaining=items,
            total_weight_kg=0.0,
            placed_volume_mm3=0,
            fitness=0.0,
        )
        seeded_state = self._build_column_seed_state(pallet, items)
        best_state = seeded_state or initial_state
        if seeded_state and self._is_complete(seeded_state):
            return self._finalize_result(task_id, pallet, seeded_state, request)

        beam = [initial_state]
        if seeded_state is not None and seeded_state is not initial_state:
            beam.append(seeded_state)

        while beam and not self._time_exceeded():
            expanded: List[SearchState] = []
            improved = False
            for state in beam:
                self._nodes_expanded += 1
                if self._is_better_state(state, best_state):
                    best_state = state
                    improved = True
                if not state.remaining:
                    continue
                children = self._expand_state(pallet, state)
                if children:
                    expanded.extend(children)

            if not expanded:
                break

            expanded.sort(key=lambda state: state.fitness, reverse=True)
            beam = expanded[: self.config.beam_width]

            if beam and self._is_complete(beam[0]):
                best_state = beam[0]
                break
            if not improved and all(not child.remaining for child in beam):
                best_state = beam[0]
                break

        return self._finalize_result(task_id, pallet, best_state, request)

    def _finalize_result(
        self,
        task_id: str,
        pallet: PalletSpec,
        state: SearchState,
        request: Dict[str, Any],
    ) -> SolveResult:
        elapsed_ms = int((time.perf_counter() - self._start_time) * 1000)
        response = placements_to_response(
            task_id=task_id,
            placements=state.placed,
            remaining=state.remaining,
            solve_time_ms=elapsed_ms,
            pallet=pallet,
        )
        validation = evaluate_solution(request, response)
        metrics = score_signature(
            pallet=pallet,
            placements=state.placed,
            total_items=self._total_items,
            elapsed_ms=elapsed_ms,
        )
        return SolveResult(
            response=response,
            validation=validation,
            metrics=metrics,
            complete=not state.remaining,
            nodes_expanded=self._nodes_expanded,
            elapsed_ms=elapsed_ms,
        )

    def _expand_state(self, pallet: PalletSpec, state: SearchState) -> List[SearchState]:
        item_moves: List[Tuple[int, ItemInstance, List[Placement]]] = []
        for index, item in enumerate(state.remaining):
            moves = self._generate_moves(pallet, state, item)
            if moves:
                item_moves.append((index, item, moves))

        if not item_moves:
            return []

        item_moves.sort(
            key=lambda entry: (
                len(entry[2]),
                self._height_pressure(entry[1], pallet),
                self._top_only_bias(entry[1]),
                -entry[1].volume_mm3,
                -max(entry[1].original_dims[0] * entry[1].original_dims[1], entry[1].original_dims[0] * entry[1].original_dims[2], entry[1].original_dims[1] * entry[1].original_dims[2]),
                -entry[1].weight_kg,
            )
        )
        children: List[SearchState] = []
        for item_index, item, moves in item_moves[: self.config.topk_items]:
            next_remaining = list(state.remaining)
            next_remaining.pop(item_index)
            for placement in moves[: self.config.topk_moves]:
                new_placed = state.placed + (placement,)
                child = SearchState(
                    placed=new_placed,
                    remaining=tuple(next_remaining),
                    total_weight_kg=state.total_weight_kg + item.weight_kg,
                    placed_volume_mm3=state.placed_volume_mm3 + item.volume_mm3,
                    fitness=self._state_fitness(
                        pallet=pallet,
                        placed=new_placed,
                        remaining=next_remaining,
                        elapsed_ms=self._elapsed_ms(),
                    ),
                )
                children.append(child)
        return children

    def _generate_moves(self, pallet: PalletSpec, state: SearchState, item: ItemInstance) -> List[Placement]:
        placements: List[Tuple[Tuple[float, float, float, float, float, float], Placement]] = []
        x_candidates, y_candidates, z_candidates = self._candidate_coordinates(state.placed)
        orientations = legal_orientations(item)

        for orientation in orientations:
            length_mm, width_mm, height_mm = orientation.dims
            for z_mm in z_candidates:
                if z_mm + height_mm > pallet.max_height_mm:
                    continue
                for y_mm in y_candidates:
                    if y_mm + width_mm > pallet.width_mm:
                        continue
                    for x_mm in x_candidates:
                        if x_mm + length_mm > pallet.length_mm:
                            continue
                        placement = Placement(
                            item=item,
                            x_mm=x_mm,
                            y_mm=y_mm,
                            z_mm=z_mm,
                            dims=orientation.dims,
                            rotation_code=orientation.rotation_code,
                        )
                        ok, _reason = can_place(
                            pallet,
                            state.placed,
                            placement,
                            state.total_weight_kg,
                            fragile_as_hard=self.config.fragile_as_hard,
                        )
                        if not ok:
                            continue
                        placements.append((self._move_priority(placement, state.placed, pallet), placement))

        placements.sort(key=lambda item: item[0], reverse=True)
        return [placement for _, placement in placements]

    def _candidate_coordinates(self, placed: Sequence[Placement]) -> Tuple[List[int], List[int], List[int]]:
        x_values = {0}
        y_values = {0}
        z_values = {0}
        for placement in placed:
            x_values.update({placement.x_mm, placement.x_max})
            y_values.update({placement.y_mm, placement.y_max})
            z_values.update({placement.z_mm, placement.z_max})
        return sorted(x_values), sorted(y_values), sorted(z_values)

    def _move_priority(
        self,
        placement: Placement,
        placed: Sequence[Placement],
        pallet: PalletSpec,
    ) -> Tuple[float, float, float, float, float, float]:
        support_ratio = 1.0
        if placement.z_mm > 0 and placement.base_area_mm2:
            support_ratio = sum(
                max(
                    0,
                    min(placement.x_max, other.x_max) - max(placement.x_mm, other.x_mm),
                )
                * max(
                    0,
                    min(placement.y_max, other.y_max) - max(placement.y_mm, other.y_mm),
                )
                for other in placed
                if other.z_max == placement.z_mm
            ) / placement.base_area_mm2

        wall_contacts = 0
        if placement.x_mm == 0:
            wall_contacts += 1
        if placement.y_mm == 0:
            wall_contacts += 1
        if placement.z_mm == 0:
            wall_contacts += 1
        if placement.x_max == pallet.length_mm:
            wall_contacts += 1
        if placement.y_max == pallet.width_mm:
            wall_contacts += 1

        base_fill = placement.base_area_mm2 / max(pallet.length_mm * pallet.width_mm, 1)
        top_only_penalty = float(self._top_only_bias(placement.item))
        return (
            support_ratio,
            wall_contacts,
            base_fill,
            -float(placement.z_mm),
            -float(placement.y_mm),
            -float(placement.x_mm) - top_only_penalty,
        )

    def _state_fitness(
        self,
        pallet: PalletSpec,
        placed: Sequence[Placement],
        remaining: Sequence[ItemInstance],
        elapsed_ms: int,
    ) -> float:
        metrics = score_signature(
            pallet=pallet,
            placements=placed,
            total_items=self._total_items,
            elapsed_ms=elapsed_ms,
        )
        placed_count = len(placed)
        remaining_volume = sum(item.volume_mm3 for item in remaining)
        volume_upper_bound = min(1.0, (sum(item.volume_mm3 for item in remaining) + sum(p.volume_mm3 for p in placed)) / max(pallet.volume_mm3, 1))
        fragile_penalty = 5.0 * max(0.0, 1.0 - metrics["fragility_score"])
        return (
            1000.0 * placed_count
            + 200.0 * metrics["item_coverage"]
            + 120.0 * metrics["volume_utilization"]
            + 40.0 * volume_upper_bound
            + 10.0 * (remaining_volume / max(pallet.volume_mm3, 1))
            - fragile_penalty
        )

    def _sort_initial_items(self, items: Sequence[ItemInstance]) -> List[ItemInstance]:
        return sorted(
            items,
            key=lambda item: (
                self._height_pressure(item, self._pallet),
                -item.volume_mm3,
                self._top_only_bias(item),
                -max(item.original_dims),
                -item.weight_kg,
                item.sku_id,
                item.instance_index,
            ),
        )

    def _top_only_bias(self, item: ItemInstance) -> int:
        return 1 if (item.fragile or not item.stackable) else 0

    def _height_pressure(self, item: ItemInstance, pallet: Optional[PalletSpec]) -> int:
        if pallet is None:
            return 1
        tallest_orientation = max(orientation.dims[2] for orientation in legal_orientations(item))
        return 0 if tallest_orientation >= int(0.75 * pallet.max_height_mm) else 1

    def _build_column_seed_state(
        self,
        pallet: PalletSpec,
        items: Sequence[ItemInstance],
    ) -> Optional[SearchState]:
        plans = self._build_column_plans(items, pallet)
        if not plans:
            return None
        placed, remaining = self._pack_columns_on_floor(plans, pallet)
        if not placed:
            return None
        return SearchState(
            placed=tuple(placed),
            remaining=tuple(remaining),
            total_weight_kg=sum(placement.item.weight_kg for placement in placed),
            placed_volume_mm3=sum(placement.volume_mm3 for placement in placed),
            fitness=self._state_fitness(
                pallet=pallet,
                placed=placed,
                remaining=remaining,
                elapsed_ms=0,
            ),
        )

    def _build_column_plans(
        self,
        items: Sequence[ItemInstance],
        pallet: PalletSpec,
    ) -> List[ColumnPlan]:
        remaining = list(items)
        plans: List[ColumnPlan] = []
        while remaining:
            best_plan: Optional[ColumnPlan] = None
            best_ids: Optional[set[Tuple[str, int]]] = None
            seeds = sorted(remaining, key=lambda item: item.volume_mm3, reverse=True)[: min(len(remaining), 8)]
            for seed in seeds:
                for orientation in legal_orientations(seed):
                    plan, used_ids = self._build_single_column(remaining, orientation.dims[:2], pallet)
                    if plan is None or not used_ids:
                        continue
                    if best_plan is None or self._better_column_plan(plan, best_plan):
                        best_plan = plan
                        best_ids = used_ids
            if best_plan is None or best_ids is None:
                break
            remaining = [
                item
                for item in remaining
                if (item.sku_id, item.instance_index) not in best_ids
            ]
            plans.append(best_plan)
        return plans

    def _build_single_column(
        self,
        items: Sequence[ItemInstance],
        base_dims: Tuple[int, int],
        pallet: PalletSpec,
    ) -> Tuple[Optional[ColumnPlan], set[Tuple[str, int]]]:
        compatible: List[Tuple[ItemInstance, Orientation]] = []
        for item in items:
            matched_orientation = None
            for orientation in legal_orientations(item):
                if orientation.dims[:2] == base_dims:
                    matched_orientation = orientation
                    break
            if matched_orientation is not None:
                compatible.append((item, matched_orientation))

        compatible.sort(
            key=lambda entry: (
                self._top_only_bias(entry[0]),
                -entry[0].weight_kg,
                -entry[0].volume_mm3,
                entry[0].sku_id,
                entry[0].instance_index,
            )
        )

        stack: List[Tuple[ItemInstance, Orientation]] = []
        used_ids: set[Tuple[str, int]] = set()
        current_height = 0
        current_weight = 0.0
        top_only_started = False
        for item, orientation in compatible:
            next_height = current_height + orientation.dims[2]
            if next_height > pallet.max_height_mm:
                continue
            if current_weight + item.weight_kg > pallet.max_weight_kg + 1e-9:
                continue
            if top_only_started and self._top_only_bias(item) == 0:
                continue
            stack.append((item, orientation))
            used_ids.add((item.sku_id, item.instance_index))
            current_height = next_height
            current_weight += item.weight_kg
            top_only_started = top_only_started or self._top_only_bias(item) == 1

        if not stack:
            return None, set()
        plan = ColumnPlan(
            items=tuple(stack),
            base_dims=base_dims,
            total_height_mm=current_height,
            total_weight_kg=current_weight,
            total_volume_mm3=sum(item.volume_mm3 for item, _ in stack),
        )
        return plan, used_ids

    def _better_column_plan(self, candidate: ColumnPlan, incumbent: ColumnPlan) -> bool:
        if len(candidate.items) != len(incumbent.items):
            return len(candidate.items) > len(incumbent.items)
        if candidate.total_volume_mm3 != incumbent.total_volume_mm3:
            return candidate.total_volume_mm3 > incumbent.total_volume_mm3
        return candidate.total_height_mm > incumbent.total_height_mm

    def _pack_columns_on_floor(
        self,
        plans: Sequence[ColumnPlan],
        pallet: PalletSpec,
    ) -> Tuple[List[Placement], List[ItemInstance]]:
        ordered_plans = sorted(
            plans,
            key=lambda plan: (
                -(plan.base_dims[0] * plan.base_dims[1]),
                -plan.total_height_mm,
                -plan.total_volume_mm3,
            ),
        )
        best_placed: List[Placement] = []
        best_remaining: List[ItemInstance] = [item for plan in ordered_plans for item, _ in plan.items]

        def dfs(
            index: int,
            floor_placements: List[Tuple[int, int, int, int]],
            placed: List[Placement],
            remaining: List[ItemInstance],
        ) -> None:
            nonlocal best_placed, best_remaining
            if index == len(ordered_plans):
                if len(placed) > len(best_placed):
                    best_placed = list(placed)
                    best_remaining = list(remaining)
                elif len(placed) == len(best_placed):
                    if sum(p.volume_mm3 for p in placed) > sum(p.volume_mm3 for p in best_placed):
                        best_placed = list(placed)
                        best_remaining = list(remaining)
                return

            plan = ordered_plans[index]
            placements_added = False
            for xy in self._candidate_column_positions(plan, floor_placements, pallet):
                placements_added = True
                x_mm, y_mm = xy
                rect = (x_mm, y_mm, x_mm + plan.base_dims[0], y_mm + plan.base_dims[1])
                next_placed = list(placed)
                z_mm = 0
                for item, orientation in plan.items:
                    next_placed.append(
                        Placement(
                            item=item,
                            x_mm=x_mm,
                            y_mm=y_mm,
                            z_mm=z_mm,
                            dims=orientation.dims,
                            rotation_code=orientation.rotation_code,
                        )
                    )
                    z_mm += orientation.dims[2]
                dfs(index + 1, floor_placements + [rect], next_placed, list(remaining))

            if (not placements_added) or len(best_placed) < len(placed) + sum(len(other.items) for other in ordered_plans[index + 1 :]):
                dfs(
                    index + 1,
                    list(floor_placements),
                    list(placed),
                    remaining + [item for item, _ in plan.items],
                )

        dfs(0, [], [], [])
        return best_placed, best_remaining

    def _candidate_column_positions(
        self,
        plan: ColumnPlan,
        floor_placements: Sequence[Tuple[int, int, int, int]],
        pallet: PalletSpec,
    ) -> List[Tuple[int, int]]:
        x_candidates = {0}
        y_candidates = {0}
        for x0, y0, x1, y1 in floor_placements:
            x_candidates.update({x0, x1})
            y_candidates.update({y0, y1})

        positions: List[Tuple[int, int]] = []
        for y_mm in sorted(y_candidates):
            for x_mm in sorted(x_candidates):
                x_max = x_mm + plan.base_dims[0]
                y_max = y_mm + plan.base_dims[1]
                if x_max > pallet.length_mm or y_max > pallet.width_mm:
                    continue
                if any(
                    max(0, min(x_max, other_x1) - max(x_mm, other_x0)) > 0
                    and max(0, min(y_max, other_y1) - max(y_mm, other_y0)) > 0
                    for other_x0, other_y0, other_x1, other_y1 in floor_placements
                ):
                    continue
                positions.append((x_mm, y_mm))
        return positions

    def _is_better_state(self, candidate: SearchState, incumbent: SearchState) -> bool:
        if candidate.placed_count != incumbent.placed_count:
            return candidate.placed_count > incumbent.placed_count
        if candidate.placed_volume_mm3 != incumbent.placed_volume_mm3:
            return candidate.placed_volume_mm3 > incumbent.placed_volume_mm3
        return candidate.fitness > incumbent.fitness

    def _is_complete(self, state: SearchState) -> bool:
        return not state.remaining

    def _time_exceeded(self) -> bool:
        return (time.perf_counter() - self._start_time) >= self.config.time_limit_s

    def _elapsed_ms(self) -> int:
        return int((time.perf_counter() - self._start_time) * 1000)


def solve_request(
    request: Dict[str, Any],
    config: Optional[SolverConfig] = None,
) -> SolveResult:
    return SinglePalletSolver(config=config).solve(request)


def solve_file(
    request_path: Path,
    response_path: Optional[Path] = None,
    config: Optional[SolverConfig] = None,
) -> SolveResult:
    with request_path.open("r", encoding="utf-8") as handle:
        request = json.load(handle)
    result = solve_request(request, config=config)
    if response_path is not None:
        response_path.parent.mkdir(parents=True, exist_ok=True)
        with response_path.open("w", encoding="utf-8") as handle:
            json.dump(result.response, handle, indent=2, ensure_ascii=False)
    return result


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Solve a hackathon 3D packing request.")
    parser.add_argument("request", type=Path, help="Path to request JSON")
    parser.add_argument("--output", type=Path, help="Optional output response path")
    parser.add_argument("--time-limit-s", type=float, default=8.0, help="Per-case time limit")
    parser.add_argument("--beam-width", type=int, default=6, help="Beam width")
    parser.add_argument("--topk-items", type=int, default=4, help="Number of candidate items per state")
    parser.add_argument("--topk-moves", type=int, default=12, help="Number of candidate moves per item")
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    result = solve_file(
        request_path=args.request,
        response_path=args.output,
        config=SolverConfig(
            time_limit_s=args.time_limit_s,
            beam_width=args.beam_width,
            topk_items=args.topk_items,
            topk_moves=args.topk_moves,
        ),
    )
    print(json.dumps(
        {
            "complete": result.complete,
            "elapsed_ms": result.elapsed_ms,
            "nodes_expanded": result.nodes_expanded,
            "validation": result.validation,
            "metrics": result.metrics,
            "response_path": str(args.output) if args.output else None,
        },
        indent=2,
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    main()
