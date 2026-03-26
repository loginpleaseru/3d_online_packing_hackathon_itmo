"""
RelDen KPI: voxel-based occupancy ratio below the upper envelope.
Uses a 20x20x20 grid (configurable). Torch-accelerated when available.
"""
from __future__ import annotations
from typing import List, Dict

import numpy as np

from core.placement import Placement
from core.container import Container
from core.items import Item
from core.geometry import max_height
from kpi.base_kpi import BaseKPI


class RelDensityKPI(BaseKPI):
    """
    Relative Density = occupied_voxels_below_envelope / total_voxels_below_envelope.
    Higher is better.
    """
    name = "rel_den"

    def __init__(self, grid_size: int = 20, use_torch: bool = True):
        self.grid_size = grid_size
        self._torch_available = False
        if use_torch:
            try:
                import torch
                self._torch = torch
                self._torch_available = True
            except ImportError:
                pass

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

        G = self.grid_size
        cw, ch, cd = container.width, container.height, h_star

        if self._torch_available:
            return self._compute_torch(placements, cw, ch, cd, G)
        return self._compute_numpy(placements, cw, ch, cd, G)

    def _compute_numpy(
        self, placements: List[Placement], cw: float, ch: float, cd: float, G: int
    ) -> float:
        # Build voxel occupancy grid [G, G, G]
        grid = np.zeros((G, G, G), dtype=np.bool_)

        cell_w = cw / G
        cell_h = ch / G
        cell_d = cd / G

        for p in placements:
            ix0 = int(p.x / cell_w)
            ix1 = int((p.x + p.w - 1e-9) / cell_w) + 1
            iy0 = int(p.y / cell_h)
            iy1 = int((p.y + p.h - 1e-9) / cell_h) + 1
            iz0 = int(p.z / cell_d)
            iz1 = int((p.z + p.d - 1e-9) / cell_d) + 1
            ix0, ix1 = max(0, ix0), min(G, ix1)
            iy0, iy1 = max(0, iy0), min(G, iy1)
            iz0, iz1 = max(0, iz0), min(G, iz1)
            grid[ix0:ix1, iy0:iy1, iz0:iz1] = True

        total = G * G * G
        occupied = int(np.sum(grid))
        return occupied / total if total > 0 else 0.0

    def _compute_torch(
        self, placements: List[Placement], cw: float, ch: float, cd: float, G: int
    ) -> float:
        import torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        grid = torch.zeros(G, G, G, dtype=torch.bool, device=device)

        cell_w = cw / G
        cell_h = ch / G
        cell_d = cd / G

        for p in placements:
            ix0 = int(p.x / cell_w)
            ix1 = int((p.x + p.w - 1e-9) / cell_w) + 1
            iy0 = int(p.y / cell_h)
            iy1 = int((p.y + p.h - 1e-9) / cell_h) + 1
            iz0 = int(p.z / cell_d)
            iz1 = int((p.z + p.d - 1e-9) / cell_d) + 1
            ix0, ix1 = max(0, ix0), min(G, ix1)
            iy0, iy1 = max(0, iy0), min(G, iy1)
            iz0, iz1 = max(0, iz0), min(G, iz1)
            grid[ix0:ix1, iy0:iy1, iz0:iz1] = True

        total = G * G * G
        occupied = int(grid.sum().item())
        return occupied / total if total > 0 else 0.0
