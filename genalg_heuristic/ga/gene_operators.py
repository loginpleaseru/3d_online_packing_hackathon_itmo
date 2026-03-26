# ga/gene_operators.py
import random
import copy

from ga.gene_chromosome import Chromosome, Gene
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
        pop = sorted(population, key=lambda c: c.fitness)
        weights = [i + 1 for i in range(len(pop))]
        # returns a Chromosome
        return self.rng.choices(pop, weights=weights, k=1)[0]

    def crossover(self, p1: Chromosome, p2: Chromosome, gen):
        """Order-preserving crossover for gene lists (common OX variant)."""
        size = len(p1.genes)
        if size < 2:
            return p1.clone(), p2.clone()

        cut = self.rng.randint(1, max(1, size - 1))

        # child1: start with prefix of p1, append remaining genes from p2 preserving order
        prefix = p1.genes[:cut]
        used = {g.item_id for g in prefix}
        child1_genes = [Gene(g.item_id, g.rotation, g.ep_index) for g in prefix]
        for g in p2.genes:
            if g.item_id not in used:
                child1_genes.append(Gene(g.item_id, g.rotation, g.ep_index))

        # child2: symmetric
        prefix2 = p2.genes[:cut]
        used2 = {g.item_id for g in prefix2}
        child2_genes = [Gene(g.item_id, g.rotation, g.ep_index) for g in prefix2]
        for g in p1.genes:
            if g.item_id not in used2:
                child2_genes.append(Gene(g.item_id, g.rotation, g.ep_index))

        c1 = Chromosome()
        c2 = Chromosome()
        c1.genes = child1_genes
        c2.genes = child2_genes

        return c1, c2

    def mutate_ep(self, chrom: Chromosome):
        gene = self.rng.choice(chrom.genes)
        gene.ep_index += self.rng.randint(-2, 2)
        if gene.ep_index < 0:
            gene.ep_index = 0
        return chrom

    def mutate_rotation(self, chrom: Chromosome):
        gene = self.rng.choice(chrom.genes)
        # Prefer allowed_rotations from item metadata if available
        full_item = self.all_items.get(gene.item_id)
        if full_item is not None and getattr(full_item, "allowed_rotations", None):
            gene.rotation = self.rng.choice(full_item.allowed_rotations)
        else:
            gene.rotation = self.rng.randint(0, 5)
        return chrom

    def mutate_swap(self, chrom: Chromosome):
        if len(chrom.genes) < 2:
            return chrom
        i, j = self.rng.sample(range(len(chrom.genes)), 2)
        chrom.genes[i], chrom.genes[j] = chrom.genes[j], chrom.genes[i]
        return chrom

    def mutate(self, chrom: Chromosome, kpis, gen, w, h):
        r = self.rng.random()

        if r < 0.35:
            chrom = self.mutate_ep(chrom)
        elif r < 0.7:
            chrom = self.mutate_rotation(chrom)
        else:
            chrom = self.mutate_swap(chrom)

        # Local repair (always run) — helps convert gene edits to valid placements
        # The repair operator expects a Chromosome with genes referring to items.
        # It's acceptable to run it here to improve feasibility.
        try:
            chrom = self.repair_operator.repair(chrom)
        except Exception:
            # Repair is best-effort; don't fail mutation on exceptions.
            pass

        return chrom