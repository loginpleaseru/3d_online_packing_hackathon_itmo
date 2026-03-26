"""AbsDen KPI: volume utilization within H* (cumulative packed height)."""
from __future__ import annotations
from typing import List, Dict

from core.placement import Placement
from core.container import Container
from core.items import Item
from core.geometry import max_height
from kpi.base_kpi import BaseKPI


class AbsDensityKPI(BaseKPI):
    """
    Absolute Density = Σ(item_volumes) / (container_L × container_W × H*)
    where H* = max z+d across all placements.
    Higher is better.
    """
    name = "abs_den"

    def compute(
        self,
        placements: List[Placement],
        container: Container,
        all_items: Dict[int, Item],
        residual_items: List[Item],
    ) -> float:
        if not placements:
            return 0.0
        h_star = max_height(placements)
        if h_star < 1e-9:
            return 0.0
        used_volume = sum(p.volume() for p in placements)
        occupied_volume = container.width * container.height * h_star
        return min(1.0, used_volume / occupied_volume)
