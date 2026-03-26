"""SurfSup KPI: fraction of non-floor items with ≥75% base support."""
from __future__ import annotations
from typing import List, Dict

from core.placement import Placement
from core.container import Container
from core.items import Item
from core.geometry import compute_support_area
from kpi.base_kpi import BaseKPI


class SurfSupportKPI(BaseKPI):
    """
    SurfSup = fraction of non-floor items where supported_base_area ≥ threshold.
    threshold configurable (default 75%). Higher is better.
    """
    name = "surf_sup"

    def __init__(self, threshold: float = 0.75):
        self.threshold = threshold

    def compute(
        self,
        placements: List[Placement],
        container: Container,
        all_items: Dict[int, Item],
        residual_items: List[Item],
    ) -> float:
        if not placements:
            return 0.0
        # Items on the floor (z ≈ 0) are always fully supported
        floor_tol = 1e-6
        non_floor = [p for p in placements if p.z > floor_tol]
        if not non_floor:
            return 1.0  # all on floor → perfectly supported

        supported = sum(
            1 for p in non_floor
            if compute_support_area(p, placements) >= self.threshold
        )
        return supported / len(non_floor)
