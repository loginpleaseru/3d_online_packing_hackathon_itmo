"""CoG2D KPI: normalized radial offset of mass-weighted CoG from pallet centre."""
from __future__ import annotations
import math
from typing import List, Dict

from core.placement import Placement
from core.container import Container
from core.items import Item
from core.geometry import compute_centroid_xy
from kpi.base_kpi import BaseKPI


class CoG2DKPI(BaseKPI):
    """
    CoG2D = 1 - (|CoG - center| / max_possible_offset).
    Higher is better (CoG closer to centre).
    """
    name = "cog2d"

    def compute(
        self,
        placements: List[Placement],
        container: Container,
        all_items: Dict[int, Item],
        residual_items: List[Item],
    ) -> float:
        if not placements:
            return 0.0

        cx, cy = compute_centroid_xy(placements)
        center_x, center_y = container.center_xy()

        offset = math.sqrt((cx - center_x)**2 + (cy - center_y)**2)
        # Normalise by max possible offset (corner distance)
        max_offset = math.sqrt(center_x**2 + center_y**2) + 1e-9
        return max(0.0, 1.0 - offset / max_offset)
