# ga/gene_chromosome.py
from __future__ import annotations
import random
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple
from copy import deepcopy

from core.items import Item
from core.placement import Placement
from heuristics.maxrects3d import MaxRects3D
from core.geometry import apply_rotation


@dataclass
class Gene:
    item_id: int
    rotation: int
    ep_index: int


class Chromosome:
    """Chromosome for Extreme-Point Genetic Encoding (EPGE).

    Genes are processed in order; for each gene we attempt to place the
    corresponding item using MaxRects3D. Rotation is applied by permuting
    item dimensions using core.geometry.apply_rotation.
    """

    def __init__(self):
        self.genes: List[Gene] = []
        self.fitness: float = 0.0
        self.kpi_scores: Optional[Dict[str, float]] = None

    def clone(self) -> "Chromosome":
        c = Chromosome()
        c.genes = [Gene(g.item_id, g.rotation, g.ep_index) for g in self.genes]
        c.fitness = self.fitness
        c.kpi_scores = self.kpi_scores.copy() if self.kpi_scores else None
        return c

    def random_init(self, items: List[Item], rng: random.Random):
        """Initialize chromosome with random genes (item order, rotation, EP index)."""
        ids = [it.id for it in items]
        rng.shuffle(ids)

        self.genes = []
        for item_id in ids:
            item = next(it for it in items if it.id == item_id)
            rotations = getattr(item, "allowed_rotations", [0, 1, 2, 3, 4, 5])
            gene = Gene(
                item_id=item_id,
                rotation=rng.choice(rotations),  # only allowed rotations
                ep_index=0
            )
            self.genes.append(gene)

    def decode(
        self,
        base_maxrects: MaxRects3D,
        all_items_dict: Dict[int, Item],
        support_threshold: float = 0.60,
    ) -> Tuple[List[Placement], List[Item]]:
        """
        Decode chromosome into placements using the provided MaxRects3D instance.

        Returns:
            ga_placements: List[Placement] (placements produced by decoding the genes)
            unpacked: List[Item] (items that couldn't be placed)
        """

        # Clone the base packing state (this matches how your pipeline uses decode)
        m = base_maxrects.clone()

        base_len = len(m.placements) if hasattr(m, "placements") else 0

        # Current weight already placed in base_maxrects (fixed part)
        current_weight = sum(p.weight for p in getattr(m, "placements", []))

        unpacked: List[Item] = []

        for gene in self.genes:

            full_item = all_items_dict[gene.item_id]

            # Quick weight check
            if current_weight + getattr(full_item, "weight", 0.0) > getattr(m.container, "max_weight", float("inf")) + 1e-9:
                # cannot place due to weight limit
                unpacked.append(full_item)
                continue

            # Make a working copy and apply rotation
            item_copy = deepcopy(full_item)
            w, h, d = apply_rotation(item_copy.width, item_copy.height, item_copy.depth, gene.rotation)
            # Overwrite dimensions on copy so MaxRects sees rotated dims
            item_copy.width = w
            item_copy.height = h
            item_copy.depth = d

            # Try to place:
            # Use the internal _try_place (used in original decoder) if available.
            # We pass fixed_rotation to bias placement to the requested rotation.
            placed_ok = False
            if hasattr(m, "_try_place"):
                placed_ok = m._try_place(item_copy, fixed_rotation=gene.rotation)
            else:
                # Fallback: try an EP-based insertion method if available
                if hasattr(m, "try_insert_item_ep"):
                    placed_ok = m.try_insert_item_ep(item_copy)
                else:
                    # As last resort try a generic place/insert method if it exists
                    for candidate in ("place", "insert", "place_item", "try_place"):
                        if hasattr(m, candidate):
                            fn = getattr(m, candidate)
                            try:
                                # try common signatures (item) or (item, rotation)
                                res = fn(item_copy)
                                placed_ok = bool(res)
                            except TypeError:
                                try:
                                    res = fn(item_copy, gene.rotation)
                                    placed_ok = bool(res)
                                except Exception:
                                    placed_ok = False
                            break

            if not placed_ok:
                # couldn't place (pos exhausted or collision) — mark unpacked
                unpacked.append(full_item)
                continue

            # Last placement will be the item we just added
            new_p = m.placements[-1]

            # If placed on base (z==0) then weight is added and it's fine
            if new_p.z <= 1e-9:
                current_weight += full_item.weight
                continue

            # Otherwise verify base support fraction (same logic as original decoder)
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

            support_fraction = supported_area / base_area if base_area > 0 else 0.0

            if support_fraction < support_threshold:
                # remove the placement we just made and mark item unmatched
                m.placements.pop()
                unpacked.append(full_item)
                continue

            # successful placement: account weight
            current_weight += full_item.weight

        ga_placements = m.placements[base_len:] if hasattr(m, "placements") else []

        return ga_placements, unpacked

    def signature(self) -> Tuple[Tuple[int, int, int], ...]:
        """Compact deterministic signature for caching."""
        sig = tuple((g.item_id, g.rotation, g.ep_index) for g in self.genes)
        return sig

    def __lt__(self, other: "Chromosome"):
        return self.fitness < other.fitness

    def __repr__(self):
        return f"<Chromosome fitness={self.fitness:.4f} genes={len(self.genes)}>"