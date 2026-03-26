import random
import copy

from ga.chromosome import Chromosome
from ga.chromosome import Layer
from ga.chromosome import LayerItem
from ga.extreme_point_repair import ExtremePointRepair
from ga.layer_compaction import LayerCompaction


class GAOperators:

    def __init__(self, config, all_items, container, base_maxrects):

        self.config = config
        self.all_items = all_items
        self.rng = random.Random(config.seed)
        self.repair_operator = ExtremePointRepair(
            base_maxrects,
            all_items,
            self.rng
        )
        self.compactor = LayerCompaction(container)

    def tournament_select(self, population, generation):

        k = self.config.tournament_size(len(population), generation)

        cand = self.rng.sample(population, k)

        return max(cand, key=lambda c: c.fitness)

    def rank_select(self, population, generation):

        pop = sorted(population, key=lambda c:c.fitness)

        weights=[i+1 for i in range(len(pop))]

        return self.rng.choices(pop,weights=weights)[0]

    def crossover(self, p1, p2, generation):

        if not p1.layers or not p2.layers:
            return p1.clone(), p2.clone()

        min_layers = min(len(p1.layers), len(p2.layers))

        # Cannot crossover if parents have <=1 layer
        if min_layers <= 1:
            # return clones instead
            return p1.clone(), p2.clone()

        cut = self.rng.randint(1, min_layers - 1)

        c1 = p1.clone()
        c2 = p2.clone()

        c1.layers = (
            p1.layers[:cut] +
            copy.deepcopy(p2.layers[cut:])
        )

        c2.layers = (
            p2.layers[:cut] +
            copy.deepcopy(p1.layers[cut:])
        )

        c1.layers, c1.unpacked_items = self._repair_chromosome(c1, [p1, p2])
        c2.layers, c2.unpacked_items = self._repair_chromosome(c2, [p1, p2])

        return c1, c2

    def _repair_chromosome(self, child, parents):

        seen = set()
        valid_layers = []

        parent_items = set()

        for p in parents:

            for l in p.layers:
                for it in l.items:
                    parent_items.add(it.item_id)

            for it in p.unpacked_items:
                parent_items.add(it.id)

        for layer in child.layers:

            new_items = []

            for it in layer.items:

                if it.item_id not in seen and it.item_id in parent_items:

                    seen.add(it.item_id)
                    new_items.append(it)

            if new_items:
                layer.items = new_items
                valid_layers.append(layer)

        missing = parent_items - seen

        unpacked = [self.all_items[i] for i in missing]

        return valid_layers, unpacked

    def mutate(self, chromosome, kpis, generation, container_w, container_h):

        if not chromosome.layers:
            return chromosome

        layer = self.rng.choice(chromosome.layers)

        if not layer.items:
            return chromosome

        item = self.rng.choice(layer.items)

        full = self.all_items[item.item_id]

        if full.allowed_rotations:

            new_rot = self.rng.choice(full.allowed_rotations)

            from core.geometry import apply_rotation

            w, h, d = apply_rotation(
                full.width,
                full.height,
                full.depth,
                new_rot
            )

            item.rotation = new_rot
            item.w = w
            item.h = h
            item.d = d

        if self.rng.random() < 0.3:
            self.rng.shuffle(layer.items)
        if self.rng.random() < 0.45:
            chromosome = self.compactor.compact(chromosome)
        # 🔧 Extreme Point Local Repair
        if self.rng.random() < 0.35:
            chromosome = self.repair_operator.repair(chromosome)

        return chromosome