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
    - max_gap_mm: maximum empty gap introduced along one axis when shrinking boxes
    """

    min_items: int = 10
    max_items: int = 18
    min_size_mm: int = 80
    max_gap_mm: int = 24

    pallet_length_mm: int = 1200
    pallet_width_mm: int = 800
    pallet_height_mm: int = 1800
    max_weight_kg: float = 1500.0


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


def _split_node(
    rng: random.Random,
    node: BoxNode,
    *,
    next_id_start: int,
    min_size_mm: int,
    max_gap_mm: int,
) -> Optional[Tuple[BoxNode, BoxNode, Dict[str, Any], int]]:
    """Attempt to split a node into two children. Returns (child1, child2, split_meta, next_id) or None."""
    axes = _splittable_axes(node, min_size_mm=min_size_mm, max_gap_mm=max_gap_mm)
    if not axes:
        return None

    axis = rng.choice(axes)
    total = node.dims[axis]
    min_dim = min_size_mm + 2 * max_gap_mm

    ratio_used: float | None = None
    first_len = second_len = 0

    # Try a few times to find a good cut between 0.3–0.7 that respects min_dim.
    for _ in range(8):
        ratio = rng.uniform(0.3, 0.7)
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


def _shrink_with_gaps(
    rng: random.Random,
    pos: Point,
    dims: Dims,
    *,
    min_size_mm: int,
    max_gap_mm: int,
) -> Tuple[Point, Dims, Dict[str, Any]]:
    """
    Shrink a box inside its cell to leave some empty space (gaps) along each axis.
    The resulting box is still fully contained in the original cell.
    """
    new_pos = [0, 0, 0]
    new_dims = [0, 0, 0]
    gaps_meta: Dict[str, Any] = {"gaps": []}

    axis_names = ["length", "width", "height"]

    for axis in range(3):
        dim = dims[axis]

        # Do not shrink along Z (height) – keep vertical extent and position as-is.
        if axis == 2:
            total_gap = 0
            gap_before = 0
            gap_after = 0
            new_dim = dim
            coord = pos[axis]
        else:
            max_total_gap = min(max_gap_mm, max(0, dim - min_size_mm))
            if max_total_gap > 0:
                total_gap = rng.randint(0, max_total_gap)
                gap_before = rng.randint(0, total_gap)
                gap_after = total_gap - gap_before
            else:
                total_gap = 0
                gap_before = 0
                gap_after = 0

            new_dim = dim - total_gap
            coord = pos[axis] + gap_before

        new_pos[axis] = coord
        new_dims[axis] = new_dim

        gaps_meta["gaps"].append(
            {
                "axis": axis_names[axis],
                "gap_before_mm": gap_before,
                "gap_after_mm": gap_after,
            }
        )

    return tuple(new_pos), tuple(new_dims), gaps_meta


def generate_case(task_id: str, *, seed: int, config: GeneratorConfig) -> Dict[str, Any]:
    """
    Generate a single synthetic packing case.

    Strategy:
    - Start from a full pallet-sized box.
    - Iteratively pick a random leaf box and split it along a random axis
      with a random ratio in [0.3, 0.7], respecting `min_size_mm`.
    - After we have a target number of leaves, shrink each leaf within its
      cell to introduce small random gaps (≤ `max_gap_mm`) while keeping
      boxes non-overlapping and inside the pallet.
    - Build a request JSON with one box per leaf and an oracle ground-truth
      layout that exactly matches how they were generated.
    """
    rng = random.Random(seed)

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

    # Iteratively split until we reach the desired number of leaves,
    # or we run out of splittable boxes.
    while len(leaves) < target_items:
        splittable = [node for node in leaves if _splittable_axes(node, min_size_mm=config.min_size_mm, max_gap_mm=config.max_gap_mm)]
        if not splittable:
            break
        node = rng.choice(splittable)
        result = _split_node(
            rng,
            node,
            next_id_start=next_id,
            min_size_mm=config.min_size_mm,
            max_gap_mm=config.max_gap_mm,
        )
        if result is None:
            # This node turned out to be unsplittable; try again with others.
            # Remove it from consideration next time.
            leaves = [leaf for leaf in leaves if leaf is not node]
            leaves.append(node)
            continue

        child1, child2, split_meta, next_id = result
        splits_meta.append(split_meta)
        nodes.extend([child1, child2])

        leaves.remove(node)
        leaves.extend([child1, child2])

    # Now shrink each leaf to introduce realistic small gaps.
    boxes: List[Dict[str, Any]] = []
    placements: List[Dict[str, Any]] = []
    box_nodes_meta: List[Dict[str, Any]] = []

    total_items_volume = 0

    for idx, leaf in enumerate(leaves):
        shrunk_pos, shrunk_dims, gaps_meta = _shrink_with_gaps(
            rng,
            leaf.pos,
            leaf.dims,
            min_size_mm=config.min_size_mm,
            max_gap_mm=config.max_gap_mm,
        )

        length_mm, width_mm, height_mm = shrunk_dims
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
                    "x_mm": int(shrunk_pos[0]),
                    "y_mm": int(shrunk_pos[1]),
                    "z_mm": int(shrunk_pos[2]),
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
                    "x_mm": int(shrunk_pos[0]),
                    "y_mm": int(shrunk_pos[1]),
                    "z_mm": int(shrunk_pos[2]),
                },
                "box_dimensions": {
                    "length_mm": int(length_mm),
                    "width_mm": int(width_mm),
                    "height_mm": int(height_mm),
                },
                "gaps": gaps_meta["gaps"],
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

    # Mark a subset of true top-layer boxes as non-stackable.
    if top_indices:
        # Aim for up to ~25% of items as non-stackable, but at least 1 if enough items.
        max_non_stackable = max(1, len(leaves) // 4)
        k = min(len(top_indices), max_non_stackable)
        non_stackable_indices = set(rng.sample(top_indices, k))
    else:
        non_stackable_indices = set()

    for idx, box in enumerate(boxes):
        # Boxes selected in non_stackable_indices are forced to be top-layer
        # by construction above, so validator-style rules about stacking
        # will always be satisfied.
        box["stackable"] = idx not in non_stackable_indices

    fill_ratio = total_items_volume / pallet_volume if pallet_volume > 0 else 0.0

    ground_truth_response: Dict[str, Any] = {
        "task_id": task_id,
        "solver_version": "generator-oracle-1.0.0",
        "solve_time_ms": 0,
        "placements": placements,
        "unplaced": [],
    }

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

