"""
Post-Processing Phase 3:
1. Directional compaction (push items toward origin, steps 25→10→5→1 mm)
2. Fallback greedy placement for unplaced items
"""
from __future__ import annotations
import logging
from typing import List, Tuple

from core.placement import Placement
from core.container import Container
from core.items import Item
from core.geometry import (
    aabb_overlap, get_rotations, compute_support_area
)
from config import GENPACKConfig

logger = logging.getLogger(__name__)


def compact(
    placements: List[Placement],
    container: Container,
    config: GENPACKConfig,
) -> List[Placement]:
    """
    Directional compaction: iteratively shift each item toward (x=0, y=0, z=0)
    using discrete step sizes [25, 10, 5, 1] mm while:
    - maintaining no overlaps
    - maintaining support threshold (items not on floor need ≥ min_support)
    """
    if not config.enable_compaction:
        return placements

    steps = config.compaction_steps_mm
    result = list(placements)

    for step in steps:
        changed = True
        while changed:
            changed = False
            for i, p in enumerate(result):
                others = result[:i] + result[i + 1:]

                # Try pushing -Z (down)
                moved = _try_shift(p, 0, 0, -step, others, container, config)
                if moved is not p:
                    result[i] = moved
                    p = moved
                    changed = True

                # Try pushing -X (toward x=0)
                moved = _try_shift(p, -step, 0, 0, others, container, config)
                if moved is not p:
                    result[i] = moved
                    p = moved
                    changed = True

                # Try pushing -Y (toward y=0)
                moved = _try_shift(p, 0, -step, 0, others, container, config)
                if moved is not p:
                    result[i] = moved
                    changed = True

    logger.info(f"Compaction done: {len(result)} items")
    return result


def _try_shift(
    p: Placement,
    dx: float,
    dy: float,
    dz: float,
    others: List[Placement],
    container: Container,
    config: GENPACKConfig,
) -> Placement:
    """
    Return a shifted copy of p if the shift is valid, else return p unchanged.
    """
    from dataclasses import replace as dc_replace
    candidate = Placement(
        item_id=p.item_id,
        x=p.x + dx, y=p.y + dy, z=p.z + dz,
        w=p.w, h=p.h, d=p.d,
        rotation=p.rotation, weight=p.weight,
    )
    # Bounds check
    if not container.inside_bounds(candidate):
        return p
    # Collision check
    for o in others:
        if aabb_overlap(
            candidate.x, candidate.y, candidate.z, candidate.w, candidate.h, candidate.d,
            o.x, o.y, o.z, o.w, o.h, o.d,
        ):
            return p
    # Support check (items not on floor need minimum support)
    if candidate.z > 1e-6:
        sup = compute_support_area(candidate, others)
        if sup < config.min_support_threshold:
            return p
    return candidate


def fallback_place(
    unplaced: List[Item],
    placements: List[Placement],
    container: Container,
    config: GENPACKConfig,
) -> Tuple[List[Placement], List[Item]]:
    """
    Greedy grid-based fallback: try to insert unplaced items into remaining space.
    Searches at corners and a coarse grid on each z-level.
    Returns (new_placements, still_unplaced).
    """
    if not config.enable_fallback_placement:
        return placements, unplaced

    result = list(placements)
    still_unplaced: List[Item] = []
    N = config.fallback_grid_size

    # Candidate z-levels: floor + tops of placed items
    z_candidates = [0.0] + sorted({p.z + p.d for p in result})
    current_mass = sum(p.weight for p in result)

    for item in unplaced:
        if current_mass + item.weight > container.max_weight + 1e-9:
            still_unplaced.append(item)
            continue

        placed = False
        rotations = get_rotations(item.width, item.height, item.depth, item.allowed_rotations)

        for z in z_candidates:
            if placed:
                break
            for rot, w, h, d in rotations:
                if z + d > container.depth + 1e-6:
                    continue
                # Grid search in XY
                for ix in range(N + 1):
                    for iy in range(N + 1):
                        x = ix * (container.width - w) / N if N > 0 else 0
                        y = iy * (container.height - h) / N if N > 0 else 0
                        if x < 0 or y < 0:
                            continue
                        candidate = Placement(
                            item_id=item.id,
                            x=x, y=y, z=z,
                            w=w, h=h, d=d,
                            rotation=rot,
                            weight=item.weight,
                        )
                        if not container.inside_bounds(candidate):
                            continue
                        collision = any(
                            aabb_overlap(
                                candidate.x, candidate.y, candidate.z,
                                candidate.w, candidate.h, candidate.d,
                                o.x, o.y, o.z, o.w, o.h, o.d,
                            )
                            for o in result
                        )
                        if collision:
                            continue
                        # Support check for non-floor items
                        if z > 1e-6:
                            sup = compute_support_area(candidate, result)
                            if sup < config.min_support_threshold:
                                continue
                        result.append(candidate)
                        current_mass += item.weight
                        placed = True
                        break
                    if placed:
                        break
                if placed:
                    break

        if not placed:
            still_unplaced.append(item)

    logger.info(
        f"Fallback placement: {len(unplaced) - len(still_unplaced)} placed, "
        f"{len(still_unplaced)} remaining"
    )
    return result, still_unplaced
