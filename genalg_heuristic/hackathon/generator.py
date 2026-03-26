from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


Dims = Tuple[int, int, int]
Point = Tuple[int, int, int]


@dataclass(frozen=True)
class GeneratorConfig:
    """
    Configuration for synthetic case generation.

    The important knobs for your description are:
    - min_items / max_items: target range for number of boxes (e.g. 15–25)
    - min_size_mm: minimum edge length of any resulting box
    - max_gap_mm: used only for minimum splittable cell size (no shrinking)
    - scenario: controls split strategy and box attributes
    """

    min_items: int = 10
    max_items: int = 18
    min_size_mm: int = 80
    max_gap_mm: int = 24

    pallet_length_mm: int = 1200
    pallet_width_mm: int = 800
    pallet_height_mm: int = 1800
    max_weight_kg: float = 1500.0

    # Scenario id: many_small, mostly_big, mostly_tall, thin_upright,
    # mixed, mostly_nonstackable, mostly_fragile, weight_limited
    scenario: str = "mixed"


@dataclass
class BoxNode:
    node_id: int
    parent_id: Optional[int]
    pos: Point
    dims: Dims


def _overlap_1d(a_min: int, a_max: int, b_min: int, b_max: int) -> int:
    return max(0, min(a_max, b_max) - max(a_min, b_min))


def _splittable_axes(node: BoxNode, *, min_size_mm: int, max_gap_mm: int) -> List[int]:
    """Return axes along which the node can be safely split."""
    axes: List[int] = []
    min_dim = min_size_mm + 2 * max_gap_mm
    for axis, dim in enumerate(node.dims):
        if dim >= 2 * min_dim:
            axes.append(axis)
    return axes


SCENARIOS = {
    "many_small",
    "mostly_big",
    "mostly_tall",
    "thin_upright",
    "mixed",
    "mostly_nonstackable",
    "mostly_fragile",
    "weight_limited",
}


def _choose_axis(rng: random.Random, node: BoxNode, axes: List[int], scenario: str) -> int:
    """
    Scenario-aware axis choice. Axes: 0=length, 1=width, 2=height.

    - Default: uniform (1,1,1) so X/Y/Z are equally likely.
    - mostly_tall: prefer splitting along X/Y, rarely along Z (tall pillars).
    - thin_upright: prefer splitting along Z so we get many low-height horizontal planes.
    """
    if len(axes) == 1:
        return axes[0]

    scenario = scenario.lower()
    base_weights = {
        # Tall columns: cut mostly in X/Y, almost never in Z.
        "mostly_tall": {0: 3.0, 1: 3.0, 2: 0.08},
        # Thin upright: cut a lot in Z to make many low-height layers.
        "thin_upright": {0: 1.0, 1: 1.0, 2: 4.0},
    }.get(scenario, {0: 1.0, 1: 1.0, 2: 1.0})

    weights = [max(base_weights.get(ax, 1.0), 0.01) for ax in axes]
    return rng.choices(axes, weights=weights, k=1)[0]


def _choose_ratio(rng: random.Random, axis: int, scenario: str) -> float:
    """Choose a discrete split ratio among {0.25, 0.33, 0.5} with scenario-based weights."""
    scenario = scenario.lower()
    # (ratio, weight): e.g. many_small favors 0.5 to split both parts similarly.
    default = [(0.25, 1.0), (0.33, 1.0), (0.5, 1.0)]

    if scenario == "many_small":
        # Greatest weight for 0.5 so both parts get split again (split both children).
        dist = [(0.25, 0.2), (0.33, 0.3), (0.5, 4.0)]
    elif scenario == "mostly_big":
        dist = [(0.25, 3.0), (0.33, 1.0), (0.5, 0.5)]
    elif scenario == "mostly_tall":
        if axis in (0, 1):
            dist = [(0.25, 4.0), (0.33, 1.0), (0.5, 0.5)]
        else:
            dist = [(0.25, 1.0), (0.33, 1.0), (0.5, 2.0)]
    elif scenario == "thin_upright":
        # Along X/Y: similar to mostly_tall (narrow footprints).
        if axis in (0, 1):
            dist = [(0.25, 4.0), (0.33, 1.0), (0.5, 0.5)]
        else:
            # Along Z: favor small ratios so each box is a low-height horizontal plane.
            dist = [(0.25, 4.0), (0.33, 2.0), (0.5, 0.5)]
    elif scenario in {"mostly_nonstackable", "mostly_fragile", "weight_limited"}:
        dist = [(0.25, 1.0), (0.33, 2.0), (0.5, 2.0)]
    else:
        dist = default

    ratios, weights = zip(*dist)
    return rng.choices(ratios, weights=weights, k=1)[0]


def _split_decision_weights(scenario: str, num_leaves: int, target_items: int) -> Tuple[float, float]:
    """
    Return (weight_split, weight_skip) for weighted random choice.
    Scenario-based: e.g. many_small -> split most; mostly_big -> split rarely.
    """
    scenario = scenario.lower()
    # Base tendency to split (high = split most boxes).
    if scenario == "many_small":
        w_split, w_skip = 9.0, 0.5
    elif scenario == "mostly_big":
        w_split, w_skip = 0.6, 2.0
    elif scenario in {"mostly_tall", "thin_upright"}:
        w_split, w_skip = 3.0, 0.8
    elif scenario in {"mostly_nonstackable", "mostly_fragile"}:
        w_split, w_skip = 2.0, 1.0
    elif scenario == "weight_limited":
        w_split, w_skip = 2.5, 0.8
    else:  # mixed
        w_split, w_skip = 2.0, 1.0

    # Taper split tendency as we approach target_items so we don't overshoot.
    if target_items <= 1:
        return 0.0, 1.0
    fullness = num_leaves / target_items
    if fullness >= 1.0:
        return 0.0, 1.0
    taper = max(0.2, 1.2 - fullness)
    w_split *= taper
    return w_split, w_skip


def _split_node(
    rng: random.Random,
    node: BoxNode,
    *,
    next_id_start: int,
    min_size_mm: int,
    max_gap_mm: int,
    scenario: str,
) -> Optional[Tuple[BoxNode, BoxNode, Dict[str, Any], int]]:
    """Attempt to split a node into two children. Returns (child1, child2, split_meta, next_id) or None."""
    axes = _splittable_axes(node, min_size_mm=min_size_mm, max_gap_mm=max_gap_mm)
    if not axes:
        return None

    axis = _choose_axis(rng, node, axes, scenario)
    total = node.dims[axis]
    min_dim = min_size_mm + 2 * max_gap_mm

    ratio_used: float | None = None
    first_len = second_len = 0

    for _ in range(8):
        ratio = _choose_ratio(rng, axis, scenario)
        cut = int(round(total * ratio))
        cut = max(min_dim, min(total - min_dim, cut))
        first_len = cut
        second_len = total - cut
        if first_len >= min_dim and second_len >= min_dim:
            ratio_used = ratio
            break

    if ratio_used is None:
        return None

    dim1 = list(node.dims)
    dim2 = list(node.dims)
    dim1[axis] = first_len
    dim2[axis] = second_len

    pos1 = list(node.pos)
    pos2 = list(node.pos)
    pos2[axis] += first_len

    child1 = BoxNode(
        node_id=next_id_start,
        parent_id=node.node_id,
        pos=tuple(pos1),
        dims=tuple(dim1),
    )
    child2 = BoxNode(
        node_id=next_id_start + 1,
        parent_id=node.node_id,
        pos=tuple(pos2),
        dims=tuple(dim2),
    )

    axis_names = ["length", "width", "height"]
    split_meta = {
        "parent_id": node.node_id,
        "child_ids": [child1.node_id, child2.node_id],
        "axis": axis_names[axis],
        "raw_ratio": ratio_used,
    }

    return child1, child2, split_meta, next_id_start + 2


def generate_case(task_id: str, *, seed: int, config: GeneratorConfig) -> Dict[str, Any]:
    """
    Generate a single synthetic packing case.

    Strategy:
    - Start from a full pallet-sized box (root). Store the split tree (nodes + splits).
    - Breadth-first: queue of leaves to consider; pop from front; when splitting,
      add both children at the end of the queue (split both children).
    - For each node, decide whether to split using scenario-based weights (split vs skip).
    - Axis and ratio are chosen by weighted sampling (scenario-based weights).
    - After target number of leaves, use each leaf cell as the box (no shrinking).
    - Only top-layer items may have stackable=False; only top or one-below with light (<2kg)
      above may be fragile. For weight_limited, ground truth drops top boxes so total ≤ max_weight_kg.
    """
    rng = random.Random(seed)

    if config.min_items == config.max_items:
        target_items = config.min_items
    else:
        target_items = rng.randint(config.min_items, config.max_items)

    pallet_dims: Dims = (
        int(config.pallet_length_mm),
        int(config.pallet_width_mm),
        int(config.pallet_height_mm),
    )
    pallet_volume = pallet_dims[0] * pallet_dims[1] * pallet_dims[2]

    # Start from a single full pallet box.
    root = BoxNode(
        node_id=0,
        parent_id=None,
        pos=(0, 0, 0),
        dims=pallet_dims,
    )
    leaves: List[BoxNode] = [root]
    nodes: List[BoxNode] = [root]
    splits_meta: List[Dict[str, Any]] = []
    next_id = 1

    # Process leaves by largest volume first so we don't leave one huge box from the first cut.
    # Still add both children after a split (split both children); next iteration we pick the
    # largest splittable leaf again.
    scenario = config.scenario.lower()

    def _leaf_volume(nd: BoxNode) -> int:
        return nd.dims[0] * nd.dims[1] * nd.dims[2]

    # Split until we have exactly target_items leaves (deterministic count).
    # Seed only affects which node we split and how (axis/ratio), not whether we split.
    while len(leaves) < target_items:
        splittable = [
            n for n in leaves
            if _splittable_axes(n, min_size_mm=config.min_size_mm, max_gap_mm=config.max_gap_mm)
        ]
        if not splittable:
            break
        # Sort by volume descending; scenario weights can bias which we pick (e.g. largest first).
        splittable.sort(key=_leaf_volume, reverse=True)
        w_split, w_skip = _split_decision_weights(scenario, len(leaves), target_items)
        # Choose which node to split: prefer earlier (larger) when w_split is high, else random.
        if w_split >= w_skip and splittable:
            node = splittable[0]
        else:
            node = rng.choice(splittable)

        result = _split_node(
            rng,
            node,
            next_id_start=next_id,
            min_size_mm=config.min_size_mm,
            max_gap_mm=config.max_gap_mm,
            scenario=config.scenario,
        )
        if result is None:
            # This node couldn't be split (ratio failed); try other splittable nodes.
            for other in splittable:
                if other is node:
                    continue
                result = _split_node(
                    rng,
                    other,
                    next_id_start=next_id,
                    min_size_mm=config.min_size_mm,
                    max_gap_mm=config.max_gap_mm,
                    scenario=config.scenario,
                )
                if result is not None:
                    node = other
                    break
        if result is None:
            break
        child1, child2, split_meta, next_id = result
        splits_meta.append(split_meta)
        nodes.extend([child1, child2])
        leaves.remove(node)
        leaves.extend([child1, child2])

    # Use leaf cells as-is (no shrinking).
    boxes: List[Dict[str, Any]] = []
    placements: List[Dict[str, Any]] = []
    box_nodes_meta: List[Dict[str, Any]] = []

    total_items_volume = 0

    for idx, leaf in enumerate(leaves):
        length_mm, width_mm, height_mm = leaf.dims[0], leaf.dims[1], leaf.dims[2]
        volume = length_mm * width_mm * height_mm
        total_items_volume += volume

        sku_id = f"SKU-{idx:03d}"

        boxes.append(
            {
                "sku_id": sku_id,
                "description": f"Generated box {idx}",
                "length_mm": int(length_mm),
                "width_mm": int(width_mm),
                "height_mm": int(height_mm),
                # Scenario-specific assignment later
                "weight_kg": 1.0,
                "quantity": 1,
                "strict_upright": False,
                "fragile": False,
                "stackable": True,  # may be adjusted below
            }
        )

        placements.append(
            {
                "sku_id": sku_id,
                "instance_index": 0,
                "position": {
                    "x_mm": int(leaf.pos[0]),
                    "y_mm": int(leaf.pos[1]),
                    "z_mm": int(leaf.pos[2]),
                },
                "dimensions_placed": {
                    "length_mm": int(length_mm),
                    "width_mm": int(width_mm),
                    "height_mm": int(height_mm),
                },
                "rotation_code": "LWH",
            }
        )

        box_nodes_meta.append(
            {
                "node_id": leaf.node_id,
                "parent_id": leaf.parent_id,
                "sku_id": sku_id,
                "cell_position": {
                    "x_mm": int(leaf.pos[0]),
                    "y_mm": int(leaf.pos[1]),
                    "z_mm": int(leaf.pos[2]),
                },
                "cell_dimensions": {
                    "length_mm": int(leaf.dims[0]),
                    "width_mm": int(leaf.dims[1]),
                    "height_mm": int(leaf.dims[2]),
                },
                "box_position": {
                    "x_mm": int(leaf.pos[0]),
                    "y_mm": int(leaf.pos[1]),
                    "z_mm": int(leaf.pos[2]),
                },
                "box_dimensions": {
                    "length_mm": int(length_mm),
                    "width_mm": int(width_mm),
                    "height_mm": int(height_mm),
                },
            }
        )

    # Ensure non-stackable items (stackable == False) appear only on the top layer.
    # First, build simple AABBs for placements.
    placement_boxes: List[Dict[str, int]] = []
    for placement in placements:
        pos = placement["position"]
        dims = placement["dimensions_placed"]
        x_min = int(pos["x_mm"])
        y_min = int(pos["y_mm"])
        z_min = int(pos["z_mm"])
        x_max = x_min + int(dims["length_mm"])
        y_max = y_min + int(dims["width_mm"])
        z_max = z_min + int(dims["height_mm"])
        placement_boxes.append(
            {
                "x_min": x_min,
                "y_min": y_min,
                "z_min": z_min,
                "x_max": x_max,
                "y_max": y_max,
                "z_max": z_max,
            }
        )

    # Identify boxes that have nothing directly above them (top layer).
    top_indices: List[int] = []
    for i, b1 in enumerate(placement_boxes):
        has_above = False
        for j, b2 in enumerate(placement_boxes):
            if i == j:
                continue
            # Only consider boxes whose bottom coincides with this box's top.
            if b2["z_min"] != b1["z_max"]:
                continue
            if (
                _overlap_1d(b1["x_min"], b1["x_max"], b2["x_min"], b2["x_max"]) > 0
                and _overlap_1d(b1["y_min"], b1["y_max"], b2["y_min"], b2["y_max"]) > 0
            ):
                has_above = True
                break
        if not has_above:
            top_indices.append(i)

    # Scenario-specific attributes: weight, strict_upright, fragile, stackable.
    scenario = config.scenario.lower()

    # Weights decoupled from size.
    for box in boxes:
        if scenario == "many_small":
            w = rng.uniform(1.0, 5.0)
        elif scenario == "mostly_big":
            w = rng.uniform(5.0, 20.0)
        elif scenario in {"mostly_tall", "thin_upright"}:
            w = rng.uniform(5.0, 15.0)
        elif scenario == "mostly_nonstackable":
            w = rng.uniform(1.0, 15.0)
        elif scenario == "mostly_fragile":
            w = rng.uniform(1.0, 8.0)
        elif scenario == "weight_limited":
            # Target total weight above max so ground truth must drop top boxes.
            n = max(len(boxes), 1)
            target_total = 1.35 * float(config.max_weight_kg)
            base = target_total / n
            w = rng.uniform(0.9 * base, 1.15 * base)
        else:  # mixed
            w = rng.uniform(2.0, 10.0)
        box["weight_kg"] = round(float(w), 2)

    # strict_upright initial flags.
    if scenario == "thin_upright":
        for box in boxes:
            box["strict_upright"] = True
    else:
        for box in boxes:
            box["strict_upright"] = False

    # Initial fragile candidates per scenario (will be pruned structurally below).
    fragile_candidates = set()
    if scenario == "mostly_fragile":
        for idx, box in enumerate(boxes):
            if rng.random() < 0.8:
                fragile_candidates.add(idx)

    # Stackable: keep mostly stackable, except for scenarios emphasizing non-stackable.
    if top_indices:
        if scenario == "mostly_nonstackable":
            frac = 0.8
        elif scenario == "mixed":
            frac = 0.25
        else:
            frac = 0.0

        if frac > 0:
            max_non_stackable = max(1, int(len(leaves) * frac))
            k = min(len(top_indices), max_non_stackable)
            non_stackable_indices = set(rng.sample(top_indices, k))
        else:
            non_stackable_indices = set()
    else:
        non_stackable_indices = set()

    for idx, box in enumerate(boxes):
        # Only true top-layer boxes may be non-stackable.
        box["stackable"] = idx not in non_stackable_indices
        # In mostly_fragile, keep everything stackable so fragility is the main soft constraint.
        if scenario == "mostly_fragile":
            box["stackable"] = True

    # Structural pruning for fragile: only top items, or items with at most
    # one light (<2kg) box directly above them, may remain fragile.
    fragile_flags = [False] * len(boxes)
    if fragile_candidates:
        # Precompute adjacency: for each index, which indices sit directly above.
        above_map: Dict[int, List[int]] = {i: [] for i in range(len(placement_boxes))}
        for i, b1 in enumerate(placement_boxes):
            for j, b2 in enumerate(placement_boxes):
                if i == j:
                    continue
                if b2["z_min"] != b1["z_max"]:
                    continue
                if (
                    _overlap_1d(b1["x_min"], b1["x_max"], b2["x_min"], b2["x_max"]) > 0
                    and _overlap_1d(b1["y_min"], b1["y_max"], b2["y_min"], b2["y_max"]) > 0
                ):
                    above_map[i].append(j)

        for i in fragile_candidates:
            # Direct boxes above i
            direct_above = above_map.get(i, [])
            if not direct_above:
                fragile_flags[i] = True
                continue
            # Only allow if there is at most one level above, and all above are light.
            too_deep = False
            heavy_above = False
            for j in direct_above:
                wj = boxes[j]["weight_kg"]
                if wj >= 2.0:
                    heavy_above = True
                    break
                # Check second level above j
                if above_map.get(j):
                    too_deep = True
                    break
            if not heavy_above and not too_deep:
                fragile_flags[i] = True

    for idx, box in enumerate(boxes):
        box["fragile"] = bool(fragile_flags[idx])

    fill_ratio = total_items_volume / pallet_volume if pallet_volume > 0 else 0.0

    # For weight_limited: remove top boxes from ground truth so total weight ≤ max_weight_kg.
    # Request still has all boxes; oracle has fewer placements and unplaced list (bin not full).
    ground_placements: List[Dict[str, Any]] = list(placements)
    unplaced: List[Dict[str, Any]] = []
    if scenario == "weight_limited":
        total_weight = sum(b["weight_kg"] for b in boxes)
        max_kg = float(config.max_weight_kg)
        if total_weight > max_kg:
            # (index, z_max, weight_kg) for each placement
            with_z: List[Tuple[int, int, float]] = []
            for idx, p in enumerate(placements):
                pos = p["position"]
                dims = p["dimensions_placed"]
                z_max = int(pos["z_mm"]) + int(dims["height_mm"])
                w = boxes[idx]["weight_kg"]
                with_z.append((idx, z_max, w))
            # Sort by z_max ascending (bottom first); keep from bottom until weight limit.
            with_z.sort(key=lambda x: x[1])
            kept_indices: set = set()
            running_weight = 0.0
            for idx, _z, w in with_z:
                if running_weight + w <= max_kg:
                    kept_indices.add(idx)
                    running_weight += w
            ground_placements = [p for i, p in enumerate(placements) if i in kept_indices]
            for i, p in enumerate(placements):
                if i not in kept_indices:
                    unplaced.append({
                        "sku_id": p["sku_id"],
                        "quantity_unplaced": 1,
                        "reason": "weight_limit",
                    })

    ground_truth_response: Dict[str, Any] = {
        "task_id": task_id,
        "solver_version": "generator-oracle-1.0.0",
        "solve_time_ms": 0,
        "placements": ground_placements,
        "unplaced": unplaced,
    }

    if scenario == "weight_limited" and unplaced:
        placed_volume = 0
        for p in ground_placements:
            d = p["dimensions_placed"]
            placed_volume += int(d["length_mm"]) * int(d["width_mm"]) * int(d["height_mm"])
        fill_ratio = placed_volume / pallet_volume if pallet_volume > 0 else 0.0

    box_tree = {
        "pallet": {
            "length_mm": int(pallet_dims[0]),
            "width_mm": int(pallet_dims[1]),
            "max_height_mm": int(pallet_dims[2]),
            "max_weight_kg": float(config.max_weight_kg),
        },
        "nodes": [
            {
                "node_id": node.node_id,
                "parent_id": node.parent_id,
                "position": {
                    "x_mm": int(node.pos[0]),
                    "y_mm": int(node.pos[1]),
                    "z_mm": int(node.pos[2]),
                },
                "dimensions": {
                    "length_mm": int(node.dims[0]),
                    "width_mm": int(node.dims[1]),
                    "height_mm": int(node.dims[2]),
                },
                "is_leaf": node in leaves,
            }
            for node in nodes
        ],
        "splits": splits_meta,
    }

    generator_metadata: Dict[str, Any] = {
        "fill_ratio": float(fill_ratio),
        "ground_truth_response": ground_truth_response,
        "box_tree": box_tree,
        "leaf_boxes": box_nodes_meta,
        "num_boxes": len(boxes),
        "weights_by_sku": {b["sku_id"]: b["weight_kg"] for b in boxes},
        "flags_by_sku": {
            b["sku_id"]: {"fragile": b["fragile"], "stackable": b["stackable"], "strict_upright": b["strict_upright"]}
            for b in boxes
        },
    }

    request: Dict[str, Any] = {
        "task_id": task_id,
        "pallet": {
            "length_mm": int(pallet_dims[0]),
            "width_mm": int(pallet_dims[1]),
            "max_height_mm": int(pallet_dims[2]),
            "max_weight_kg": float(config.max_weight_kg),
        },
        "boxes": boxes,
        "_generator_metadata": generator_metadata,
    }
    return request


def strip_generator_metadata(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Return a shallow copy of the request without generator-only metadata."""
    result = dict(payload)
    result.pop("_generator_metadata", None)
    return result


__all__ = ["GeneratorConfig", "generate_case", "strip_generator_metadata"]

