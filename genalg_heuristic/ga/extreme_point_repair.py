"""
Extreme Point Local Repair Mutation.

Attempts to insert unpacked items into current packing using
MaxRects extreme points (free boxes).
"""

import random


class ExtremePointRepair:

    def __init__(self, base_maxrects, all_items, rng):

        self.base_maxrects = base_maxrects
        self.all_items = all_items
        self.rng = rng

    def repair(self, chromosome):

        if not chromosome.unpacked_items:
            return chromosome

        # Reconstruct packing state
        m = self.base_maxrects.clone()

        placements, unpacked = chromosome.decode(
            self.base_maxrects,
            self.all_items
        )

        m.placements.extend(placements)

        # Attempt to insert unpacked items
        remaining = []

        items = list(unpacked)
        self.rng.shuffle(items)

        for item in items:

            inserted = m.try_insert_item_ep(item)

            if not inserted:
                remaining.append(item)

        chromosome.unpacked_items = remaining

        return chromosome