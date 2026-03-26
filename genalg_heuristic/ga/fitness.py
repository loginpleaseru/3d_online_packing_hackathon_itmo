"""
Fitness evaluator with final scoring formula.
"""

from __future__ import annotations
import logging
from typing import List, Tuple, Dict

from ga.chromosome import Chromosome
from core.placement import Placement

logger = logging.getLogger(__name__)


class FitnessEvaluator:

    def __init__(self, kpis, config, container, base_maxrects, all_items):

        self.kpis = kpis
        self.config = config
        self.container = container
        self.base_maxrects = base_maxrects
        self.fixed_placements = base_maxrects.placements
        self.all_items = all_items

        self.cache = {}

    def evaluate(self, chromosome: Chromosome):

        sig = chromosome.signature()

        if sig in self.cache:
            return self.cache[sig]

        support_threshold = getattr(self.config, "base_support_threshold", 0.60)

        ga_placements, unpacked = chromosome.decode(
            self.base_maxrects,
            self.all_items,
            support_threshold,
        )

        merged = self.fixed_placements + ga_placements

        fitness, kpis = self._compute_score(merged)

        self.cache[sig] = (fitness, kpis)

        return fitness, kpis

    def _compute_score(self, placements: List[Placement]):

        total_items = max(1, len(self.all_items))

        total_volume = sum(p.volume() for p in placements)

        volume_util = total_volume / self.container.volume()

        item_coverage = len(placements) / total_items

        fragility_violations = 0
        stackable_violations = 0

        for top in placements:

            top_item = self.all_items[top.item_id]
            top_weight = getattr(top_item, "weight", top.weight)

            for bottom in placements:

                if top.item_id == bottom.item_id:
                    continue

                if abs(top.z - (bottom.z + bottom.d)) > 1e-6:
                    continue

                overlap = self._overlap_2d(top, bottom)

                if overlap <= 0:
                    continue

                bottom_item = self.all_items[bottom.item_id]

                if getattr(bottom_item, "fragile", False) and top_weight > 2.0:
                    fragility_violations += 1

                if not getattr(bottom_item, "stackable", True):
                    stackable_violations += 1

        fragility_score = 0 if fragility_violations > 0 else 1.0

        time_score = 1.0

        base_score = (
            0.5 * volume_util
            + 0.3 * item_coverage
            + 0.1 * fragility_score
            + 0.1 * time_score
        )

        if stackable_violations > 0:
            base_score *= 0.05

        kpis = {
            "volume_utilization": volume_util,
            "item_coverage": item_coverage,
            "fragility_score": fragility_score,
            "time_score": time_score,
            "fragility_violations": fragility_violations,
            "stackable_violations": stackable_violations,
        }

        return base_score, kpis

    def _overlap_2d(self, a: Placement, b: Placement):

        dx = max(
            0,
            min(a.x + a.w, b.x + b.w)
            - max(a.x, b.x),
        )

        dy = max(
            0,
            min(a.y + a.h, b.y + b.h)
            - max(a.y, b.y),
        )

        return dx * dy

    def evaluate_batch(self, chromosomes):

        for chrom in chromosomes:

            f, k = self.evaluate(chrom)

            chrom.fitness = f
            chrom.kpi_scores = k