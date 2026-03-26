"""
Validator: checks overlaps, bounds, support threshold, and weight limit.
Removes invalid placements and returns a validation report.
"""
from __future__ import annotations
import logging
from typing import List, Tuple, Dict, Any

from core.placement import Placement
from core.container import Container
from core.items import Item
from core.geometry import placements_overlap, compute_support_area
from config import GENPACKConfig

logger = logging.getLogger(__name__)


def validate(
    placements: List[Placement],
    container: Container,
    config: GENPACKConfig,
    all_items: Dict[int, Item],
) -> Tuple[List[Placement], List[int], Dict[str, Any]]:
    """
    Validate all placements. Remove invalid ones.
    Returns (valid_placements, removed_item_ids, report_dict).
    """
    removed_ids: List[int] = []
    report: Dict[str, Any] = {
        "out_of_bounds": [],
        "overlaps": [],
        "insufficient_support": [],
        "weight_exceeded": False,
        "total_weight": 0.0,
    }

    valid: List[Placement] = []

    # 1. Bounds check
    for p in placements:
        if container.inside_bounds(p):
            valid.append(p)
        else:
            removed_ids.append(p.item_id)
            report["out_of_bounds"].append(p.item_id)

    # 2. Overlap check — iterative removal of overlapping items (keep first)
    overlap_free: List[Placement] = []
    for p in valid:
        collides = any(placements_overlap(p, o) for o in overlap_free)
        if collides:
            removed_ids.append(p.item_id)
            report["overlaps"].append(p.item_id)
        else:
            overlap_free.append(p)
    valid = overlap_free

    # 3. Support check
    support_ok: List[Placement] = []
    for p in valid:
        if p.z < 1e-6:
            support_ok.append(p)  # floor items always supported
            continue
        sup = compute_support_area(p, valid)
        if sup >= config.min_support_threshold:
            support_ok.append(p)
        else:
            removed_ids.append(p.item_id)
            report["insufficient_support"].append(p.item_id)
    valid = support_ok

    # 4. Weight check
    if config.enforce_weight_limit:
        total_w = sum(p.weight for p in valid)
        report["total_weight"] = total_w
        if total_w > container.max_weight + 1e-9:
            report["weight_exceeded"] = True
            # Sort by weight descending and remove heaviest that cause overflow
            valid_sorted = sorted(valid, key=lambda p: p.weight)
            kept: List[Placement] = []
            running = 0.0
            for p in valid_sorted:
                if running + p.weight <= container.max_weight + 1e-9:
                    kept.append(p)
                    running += p.weight
                else:
                    removed_ids.append(p.item_id)
            valid = kept
            report["total_weight"] = running

    report["n_valid"] = len(valid)
    report["n_removed"] = len(removed_ids)

    if report["n_removed"] > 0:
        logger.warning(
            f"Validator removed {report['n_removed']} items: "
            f"bounds={len(report['out_of_bounds'])}, "
            f"overlaps={len(report['overlaps'])}, "
            f"support={len(report['insufficient_support'])}"
        )
    else:
        logger.info("Validation passed: no items removed")

    return valid, removed_ids, report
