"""Item dataclass with rotation support and JSON loading."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Any
# All 6 allowed rotation indices
ALL_ROTATIONS = [0, 1, 2, 3, 4, 5]
@dataclass
class Item:
    id: int
    width: float    # original W (X-axis)
    height: float   # original H (Y-axis)
    depth: float    # original D (Z-axis / vertical)
    weight: float
    allowed_rotations: List[int] = field(default_factory=lambda: list(ALL_ROTATIONS))
    def volume(self) -> float:
        return self.width * self.height * self.depth
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Item":
        return cls(
            id=int(d["id"]),
            width=float(d["width"]),
            height=float(d["height"]),
            depth=float(d["depth"]),
            weight=float(d.get("weight", 1.0)),
            allowed_rotations=d.get("allowed_rotations", ALL_ROTATIONS),
        )
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "width": self.width,
            "height": self.height,
            "depth": self.depth,
            "weight": self.weight,
            "allowed_rotations": self.allowed_rotations,
        }
def expand_items(items_spec: List[Dict[str, Any]]) -> List[Item]:
    """
    Expand item specs with 'quantity' field into individual Item instances.
    Each copy gets a unique ID (original_id * 1000 + copy_idx if quantity>1,
    or original_id if quantity==1).
    """
    result: List[Item] = []
    uid = 0
    for spec in items_spec:
        qty = int(spec.get("quantity", 1))
        for _ in range(qty):
            item = Item.from_dict({**spec, "id": uid})
            result.append(item)
            uid += 1
    return result
