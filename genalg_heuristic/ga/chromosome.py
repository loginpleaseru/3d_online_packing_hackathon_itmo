"""
Chromosome implementation for GENPACK GA.
Includes base-support validation to prevent floating items.
"""

from __future__ import annotations
import random
import copy
from dataclasses import dataclass, field
from typing import List, Dict, Tuple

from core.items import Item
from core.placement import Placement


@dataclass
class LayerItem:
    item_id: int
    x: float
    y: float
    rotation: int
    w: float
    h: float
    d: float
    weight: float


@dataclass
class Layer:
    z_base: float = 0.0
    items: List[LayerItem] = field(default_factory=list)
    max_d: float = 0.0

    def clone(self) -> "Layer":
        return Layer(
            z_base=self.z_base,
            items=[copy.copy(i) for i in self.items],
            max_d=self.max_d
        )


@dataclass
class Chromosome:
    layers: List[Layer] = field(default_factory=list)
    fitness: float = 0.0
    kpi_scores: Dict[str, float] = field(default_factory=dict)
    unpacked_items: List[Item] = field(default_factory=list)

    def decode(
        self,
        base_maxrects,
        all_items_dict: Dict[int, Item],
        support_threshold: float = 0.60,
    ):
        """
        Decode chromosome into placements using MaxRects3D.
        Reject placements with insufficient base support.
        """

        m = base_maxrects.clone()

        base_len = len(m.placements)

        current_weight = sum(p.weight for p in m.placements)

        unpacked = list(self.unpacked_items)

        for layer in self.layers:
            for l_item in layer.items:

                if current_weight + l_item.weight > m.container.max_weight + 1e-9:
                    unpacked.append(all_items_dict[l_item.item_id])
                    continue

                item = all_items_dict[l_item.item_id]

                placed = m._try_place(item, fixed_rotation=l_item.rotation)

                if not placed:
                    unpacked.append(item)
                    continue

                new_p = m.placements[-1]

                if new_p.z <= 1e-9:
                    current_weight += item.weight
                    continue

                base_area = new_p.w * new_p.h
                supported_area = 0.0

                for o in m.placements[:-1]:

                    if abs((o.z + o.d) - new_p.z) > 1e-6:
                        continue

                    dx = max(
                        0.0,
                        min(new_p.x + new_p.w, o.x + o.w)
                        - max(new_p.x, o.x),
                    )

                    dy = max(
                        0.0,
                        min(new_p.y + new_p.h, o.y + o.h)
                        - max(new_p.y, o.y),
                    )

                    supported_area += dx * dy

                support_fraction = supported_area / base_area if base_area > 0 else 0

                if support_fraction < support_threshold:
                    m.placements.pop()
                    unpacked.append(item)
                    continue

                current_weight += item.weight

        ga_placements = m.placements[base_len:]

        return ga_placements, unpacked

    def clone(self):
        return Chromosome(
            layers=[l.clone() for l in self.layers],
            fitness=self.fitness,
            kpi_scores=dict(self.kpi_scores),
            unpacked_items=list(self.unpacked_items),
        )

    def signature(self):
        """
        Compact deterministic signature for caching.
        """

        sig = []

        for layer in self.layers:
            sig_layer = tuple((li.item_id, li.rotation) for li in layer.items)
            sig.append(sig_layer)

        unpacked = tuple(sorted(i.id for i in self.unpacked_items))

        return (tuple(sig), unpacked)

    def __lt__(self, other):
        return self.fitness < other.fitness