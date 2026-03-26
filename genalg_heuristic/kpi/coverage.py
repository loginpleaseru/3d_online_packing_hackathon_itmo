"""Coverage KPI: fraction of residual items successfully packed."""
from __future__ import annotations
from typing import List, Dict

from core.placement import Placement
from core.container import Container
from core.items import Item
from kpi.base_kpi import BaseKPI


class CoverageKPI(BaseKPI):
    """Coverage = n_packed_residual / n_residual (0→1, higher is better)."""
    name = "coverage"

    def compute(
        self,
        placements: List[Placement],
        container: Container,
        all_items: Dict[int, Item],
        residual_items: List[Item],
    ) -> float:
        # If residual_items is empty (final report), measure over all items
        reference = residual_items if residual_items else list(all_items.values())
        if not reference:
            return 1.0
        ref_ids = {it.id for it in reference}
        packed_ids = {p.item_id for p in placements}
        packed = sum(1 for rid in ref_ids if rid in packed_ids)
        return packed / len(ref_ids)
