"""Container/Bin dataclass with collision and bounds checks."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any, TYPE_CHECKING

from core.geometry import aabb_overlap

if TYPE_CHECKING:
    from core.placement import Placement


@dataclass
class Container:
    width: float    # X dimension
    height: float   # Y dimension
    depth: float    # Z (vertical) dimension — max stack height
    max_weight: float = float("inf")

    def volume(self) -> float:
        return self.width * self.height * self.depth

    def center_xy(self):
        return self.width / 2.0, self.height / 2.0

    def inside_bounds(self, p: "Placement", tol: float = 1e-6) -> bool:
        """Return True if placement is entirely within the container."""
        return (
            p.x >= -tol and p.x + p.w <= self.width + tol
            and p.y >= -tol and p.y + p.h <= self.height + tol
            and p.z >= -tol and p.z + p.d <= self.depth + tol
        )

    def check_collision(self, p: "Placement", placements: List["Placement"], tol: float = 1e-6) -> bool:
        """Return True if `p` overlaps with any existing placement."""
        for o in placements:
            if o.item_id == p.item_id:
                continue
            if aabb_overlap(
                p.x, p.y, p.z, p.w, p.h, p.d,
                o.x, o.y, o.z, o.w, o.h, o.d,
                tol=tol,
            ):
                return True
        return False

    def total_weight(self, placements: List["Placement"]) -> float:
        return sum(p.weight for p in placements)

    def weight_ok(self, placements: List["Placement"]) -> bool:
        return self.total_weight(placements) <= self.max_weight + 1e-9

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Container":
        return cls(
            width=float(d["width"]),
            height=float(d["height"]),
            depth=float(d["depth"]),
            max_weight=float(d.get("max_weight", float("inf"))),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "depth": self.depth,
            "max_weight": self.max_weight if self.max_weight != float("inf") else None,
        }
