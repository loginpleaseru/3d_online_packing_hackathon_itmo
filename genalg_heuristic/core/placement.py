"""Placement dataclass — a packed item with final position and orientation."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class Placement:
    item_id: int
    x: float        # origin X (left face)
    y: float        # origin Y (front face)
    z: float        # origin Z (bottom face)
    w: float        # width  along X
    h: float        # height along Y
    d: float        # depth  along Z (vertical extent)
    rotation: int   # rotation index 0-5 (see geometry.py)
    weight: float = 0.0

    # ── derived properties ───────────────────────────────────────────────────
    def top_z(self) -> float:
        return self.z + self.d

    def footprint_area(self) -> float:
        return self.w * self.h

    def volume(self) -> float:
        return self.w * self.h * self.d

    def center_x(self) -> float:
        return self.x + self.w / 2.0

    def center_y(self) -> float:
        return self.y + self.h / 2.0

    def center_z(self) -> float:
        return self.z + self.d / 2.0

    def center_xy(self):
        return self.center_x(), self.center_y()

    # ── serialisation ────────────────────────────────────────────────────────
    def to_dict(self) -> Dict[str, Any]:
        return {
            "item_id":  self.item_id,
            "x": self.x, "y": self.y, "z": self.z,
            "w": self.w, "h": self.h, "d": self.d,
            "rotation": self.rotation,
            "weight":   self.weight,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Placement":
        return cls(
            item_id=int(d["item_id"]),
            x=float(d["x"]), y=float(d["y"]), z=float(d["z"]),
            w=float(d["w"]), h=float(d["h"]), d=float(d["d"]),
            rotation=int(d.get("rotation", 0)),
            weight=float(d.get("weight", 0.0)),
        )
