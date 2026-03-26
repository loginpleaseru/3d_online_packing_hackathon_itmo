"""
3D MaxRects Constructive Heuristic.

Strategy:
- Sort items by decreasing volume.
- Maintain a list of free 3D boxes (FreeBox objects).
- For each item, try all allowed rotations against all free boxes.
- Select best (box, rotation) — minimizing leftover_volume + alignment_penalty.
- Split the chosen free box into up to 3 sub-boxes.
- Prune overlapping free boxes.
- Items that don't fit become residual_items passed to the GA.
"""
from __future__ import annotations
import logging
import copy
from typing import List, Tuple, Optional, Dict

from core.geometry import FreeBox, get_rotations, aabb_overlap
from core.items import Item
from core.container import Container
from core.placement import Placement
from config import GENPACKConfig

logger = logging.getLogger(__name__)


class MaxRects3D:
    """3D MaxRects bin-packing heuristic for Phase 1."""

    def __init__(self, container: Container, config: GENPACKConfig):
        self.container = container
        self.config = config
        # Start with the entire container as one free box
        self.free_boxes: List[FreeBox] = [
            FreeBox(0, 0, 0, container.width, container.height, container.depth)
        ]
        self.placements: List[Placement] = []

    # ── Public API ────────────────────────────────────────────────────────────

    def clone(self) -> 'MaxRects3D':
        """Deep copy the internal state for GA sequence decoding."""
        m = MaxRects3D(self.container, self.config)
        m.free_boxes = copy.deepcopy(self.free_boxes)
        # Deepcopy isn't strictly needed for dataclasses if we just rebuild the list, 
        # but Placements might be modified so it's safer.
        m.placements = copy.deepcopy(self.placements)
        return m

    def pack(self, items: List[Item]) -> Tuple[List[Placement], List[Item]]:
        """
        Pack items using 3D MaxRects.
        Returns (placements, residual_items).
        """
        current_weight = sum(p.weight for p in self.placements)

        # Sort by decreasing volume; if weight_stacking enabled, sort heavy-first too.
        # For hackathon-style inputs, prefer stackable/non-fragile items earlier and
        # leave fragile / non-stackable items later so they naturally end up on top.
        if self.config.enable_weight_stacking:
            sorted_items = sorted(
                items,
                key=lambda it: (
                    getattr(it, "fragile", False),
                    not getattr(it, "stackable", True),
                    -it.weight,
                    -it.volume(),
                ),
            )
        else:
            sorted_items = sorted(
                items,
                key=lambda it: (
                    getattr(it, "fragile", False),
                    not getattr(it, "stackable", True),
                    -it.volume(),
                ),
            )

        residual: List[Item] = []

        for item in sorted_items:
            # Hard weight constraint
            if current_weight + item.weight > self.container.max_weight + 1e-9:
                residual.append(item)
                continue

            placed = self._try_place(item)
            if not placed:
                residual.append(item)
            else:
                current_weight += item.weight

        logger.info(
            f"MaxRects: placed {len(self.placements)}/{len(items)} items, "
            f"{len(residual)} residual"
        )
        return self.placements, residual

    # ── Internal Methods ──────────────────────────────────────────────────────

    def _try_place(self, item: Item, fixed_rotation: Optional[int] = None) -> bool:
        """Attempt to place item; return True if successful."""
        best = self._select_best_fit(item, fixed_rotation=fixed_rotation)
        if best is None:
            return False

        box, rot, w, h, d = best
        placement = Placement(
            item_id=item.id,
            x=box.x, y=box.y, z=box.z,
            w=w, h=h, d=d,
            rotation=rot,
            weight=item.weight,
        )
        self.placements.append(placement)
        self._split_and_prune(box, placement)
        return True

    def _select_best_fit(
        self, item: Item, fixed_rotation: Optional[int] = None
    ) -> Optional[Tuple[FreeBox, int, float, float, float]]:
        """
        Try all (free_box, rotation) combos; return best by score.
        If fixed_rotation is provided, only that rotation is considered.
        Score = leftover_volume + alignment_penalty * edge_waste.
        Lower is better.
        """
        best_score = float("inf")
        best = None

        from core.geometry import compute_support_area, apply_rotation
        from core.placement import Placement

        if fixed_rotation is not None:
            w, h, d = apply_rotation(item.width, item.height, item.depth, fixed_rotation)
            rotations = [(fixed_rotation, w, h, d)]
        else:
            rotations = get_rotations(item.width, item.height, item.depth, item.allowed_rotations)

        for box in self.free_boxes:
            for rot, w, h, d in rotations:
                if not box.can_fit(w, h, d):
                    continue

                # Support constraint: filter out floating boxes
                if box.z > 1e-6:
                    temp_p = Placement(
                        item_id=item.id,
                        x=box.x, y=box.y, z=box.z,
                        w=w, h=h, d=d,
                        rotation=rot,
                        weight=item.weight
                    )
                    sup = compute_support_area(temp_p, self.placements)
                    if sup < self.config.min_support_threshold:
                        continue

                # Weight stacking: prefer lower Z for heavier items
                if self.config.enable_weight_stacking:
                    z_bias = box.z * item.weight * 0.001
                else:
                    z_bias = 0.0

                leftover = box.volume() - w * h * d
                alignment = (
                    (box.w - w) * h * d
                    + (box.h - h) * w * d
                    + (box.d - d) * w * h
                )
                score = leftover + self.config.alignment_penalty * alignment + z_bias
                if score < best_score:
                    best_score = score
                    best = (box, rot, w, h, d)

        return best

    def _split_and_prune(self, used_box: FreeBox, p: Placement):
        """
        The core of MaxRects:
        1. For every free box that intersects with the new placement p, split it.
        2. Replace the original box with its (up to 6) axial sub-boxes.
        3. Prune redundant boxes (those fully contained in others).
        """
        # Split boxes that intersect p
        new_free_boxes: List[FreeBox] = []
        intersected_indices = []

        for i, fb in enumerate(self.free_boxes):
            if _box_overlaps_placement(fb, p, tol=1e-6):
                intersected_indices.append(i)
                # Split fb into up to 6 sub-boxes
                # X-min sub-box
                if p.x > fb.x:
                    new_free_boxes.append(FreeBox(fb.x, fb.y, fb.z, p.x - fb.x, fb.h, fb.d))
                # X-max sub-box
                if p.x + p.w < fb.x + fb.w:
                    new_free_boxes.append(FreeBox(p.x + p.w, fb.y, fb.z, (fb.x + fb.w) - (p.x + p.w), fb.h, fb.d))
                # Y-min sub-box
                if p.y > fb.y:
                    new_free_boxes.append(FreeBox(fb.x, fb.y, fb.z, fb.w, p.y - fb.y, fb.d))
                # Y-max sub-box
                if p.y + p.h < fb.y + fb.h:
                    new_free_boxes.append(FreeBox(fb.x, p.y + p.h, fb.z, fb.w, (fb.y + fb.h) - (p.y + p.h), fb.d))
                # Z-min sub-box
                if p.z > fb.z:
                    new_free_boxes.append(FreeBox(fb.x, fb.y, fb.z, fb.w, fb.h, p.z - fb.z))
                # Z-max sub-box
                if p.z + p.d < fb.z + fb.d:
                    new_free_boxes.append(FreeBox(fb.x, fb.y, p.z + p.d, fb.w, fb.h, (fb.z + fb.d) - (p.z + p.d)))

        # Remove the boxes we just split
        # Sort in reverse order to keep indices valid during removal
        for i in sorted(intersected_indices, reverse=True):
            self.free_boxes.pop(i)

        # Add the new sub-boxes
        self.free_boxes.extend(new_free_boxes)

        # Prune: remove boxes fully contained in another
        self.free_boxes = _prune_contained(self.free_boxes)
    
    def try_insert_item_ep(self, item: Item) -> bool:
        """
        Extreme Point insertion used by GA repair mutation.

        Instead of scanning full search space, this attempts placement
        using the current free_boxes as extreme points.

        This reuses the standard MaxRects scoring and constraints.
        """

        # If there are no free boxes, impossible to insert
        if not self.free_boxes:
            return False

        best = self._select_best_fit(item)

        if best is None:
            return False

        box, rot, w, h, d = best

        placement = Placement(
            item_id=item.id,
            x=box.x,
            y=box.y,
            z=box.z,
            w=w,
            h=h,
            d=d,
            rotation=rot,
            weight=item.weight,
        )

        self.placements.append(placement)

        self._split_and_prune(box, placement)

        return True


# ── Helpers ───────────────────────────────────────────────────────────────────

def _box_overlaps_placement(fb: FreeBox, p: Placement, tol: float = 1e-6) -> bool:
    return aabb_overlap(
        fb.x, fb.y, fb.z, fb.w, fb.h, fb.d,
        p.x, p.y, p.z, p.w, p.h, p.d,
        tol=tol,
    )


def _prune_contained(boxes: List[FreeBox]) -> List[FreeBox]:
    """Remove any box fully contained within another box."""
    if len(boxes) < 2:
        return boxes
    
    # Sort by volume descending to make pruning faster (larger boxes first)
    boxes = sorted(boxes, key=lambda b: b.volume(), reverse=True)
    
    result = []
    for i, a in enumerate(boxes):
        dominated = False
        for j, b in enumerate(boxes):
            if i == j:
                continue
            
            # Check if a is contained in b
            # eps-aware checks for stability
            eps = 1e-7
            if (
                b.x <= a.x + eps and b.y <= a.y + eps and b.z <= a.z + eps
                and b.x2 >= a.x2 - eps and b.y2 >= a.y2 - eps and b.z2 >= a.z2 - eps
            ):
                # Tie-break: if identical, lower index wins to avoid pruning both
                if b.volume() > a.volume() - eps:
                    if b.volume() > a.volume() + eps or j < i:
                        dominated = True
                        break
        if not dominated:
            result.append(a)
    return result

def _merge_adjacent(boxes):
    merged = True

    while merged:
        merged = False

        for i in range(len(boxes)):
            a = boxes[i]

            for j in range(i + 1, len(boxes)):
                b = boxes[j]

                # merge along X
                if (
                    a.y == b.y and a.z == b.z
                    and a.h == b.h and a.d == b.d
                ):
                    if a.x + a.w == b.x:
                        a.w += b.w
                        boxes.pop(j)
                        merged = True
                        break
                    if b.x + b.w == a.x:
                        a.x = b.x
                        a.w += b.w
                        boxes.pop(j)
                        merged = True
                        break

                # merge along Y
                if (
                    a.x == b.x and a.z == b.z
                    and a.w == b.w and a.d == b.d
                ):
                    if a.y + a.h == b.y:
                        a.h += b.h
                        boxes.pop(j)
                        merged = True
                        break
                    if b.y + b.h == a.y:
                        a.y = b.y
                        a.h += b.h
                        boxes.pop(j)
                        merged = True
                        break

                # merge along Z
                if (
                    a.x == b.x and a.y == b.y
                    and a.w == b.w and a.h == b.h
                ):
                    if a.z + a.d == b.z:
                        a.d += b.d
                        boxes.pop(j)
                        merged = True
                        break
                    if b.z + b.d == a.z:
                        a.z = b.z
                        a.d += b.d
                        boxes.pop(j)
                        merged = True
                        break

            if merged:
                break

    return boxes