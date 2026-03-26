"""
TallItem KPI: stability penalty for slender (tall) items placed off-center or high.
Per paper:
  r_i = slenderness ratio = d_i / sqrt(w_i * h_i)   (if d > sqrt(w*h), item is tall)
  d_i = distance from pallet center (horizontal)
  p_i = r_i * (0.7 * d_i/d_max + 0.3 * z_i/H*)
  score = 1 - mean(p_i) for tall items only (clamped to [0,1])
"""
from __future__ import annotations
import math
from typing import List, Dict
from core.placement import Placement
from core.container import Container
from core.items import Item
from core.geometry import max_height
from kpi.base_kpi import BaseKPI
class TallItemKPI(BaseKPI):
    """TallItem stability penalty. Higher score = fewer dangerous tall items."""
    name = "tall_item"
    def __init__(self, slenderness_factor: float = 1.0):
        self.slenderness_factor = slenderness_factor
    def compute(
        self,
        placements: List[Placement],
        container: Container,
        all_items: Dict[int, Item],
        residual_items: List[Item],
    ) -> float:
        if not placements:
            return 1.0
        h_star = max_height(placements)
        if h_star < 1e-9:
            return 1.0
        cx, cy = container.center_xy()
        # Max possible horizontal distance from centre to corner
        d_max = math.sqrt(cx**2 + cy**2) + 1e-9
        penalties = []
        for p in placements:
            base = math.sqrt(p.w * p.h) + 1e-9
            # slenderness ratio
            r_i = p.d / base
            if r_i <= self.slenderness_factor:
                continue  # not a tall item — no penalty
            # horizontal distance of item centre from pallet centre
            item_cx = p.x + p.w / 2
            item_cy = p.y + p.h / 2
            d_i = math.sqrt((item_cx - cx)**2 + (item_cy - cy)**2)
            # penalty formula from paper
            pen = r_i * (0.7 * d_i / d_max + 0.3 * p.z / h_star)
            penalties.append(pen)
        if not penalties:
            return 1.0
        mean_pen = sum(penalties) / len(penalties)
        # Normalise: raw penalty can exceed 1, clamp score to [0,1]
        return max(0.0, 1.0 - mean_pen)