"""SideSup KPI: average fraction of vertical faces with sufficient contact."""
from __future__ import annotations
from typing import List, Dict
from core.placement import Placement
from core.container import Container
from core.items import Item
from core.geometry import compute_side_support_fraction
from kpi.base_kpi import BaseKPI
class SideSupportKPI(BaseKPI):
    """
    SideSup = mean(side_support_fraction per item).
    A face counts as supported if contact area ≥ 20% of face area
    (with a wall or neighbour). Higher is better.
    """
    name = "side_sup"
    def __init__(self, contact_threshold: float = 0.20):
        self.contact_threshold = contact_threshold
    def compute(
        self,
        placements: List[Placement],
        container: Container,
        all_items: Dict[int, Item],
        residual_items: List[Item],
    ) -> float:
        if not placements:
            return 0.0
        fractions = []
        for p in placements:
            f = compute_side_support_fraction(
                p, placements, container.width, container.height,
                contact_threshold=self.contact_threshold,
            )
            fractions.append(f)
        return sum(fractions) / len(fractions)