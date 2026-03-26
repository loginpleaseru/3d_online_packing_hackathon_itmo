"""
GA Engine: main evolution loop with adaptive operators, elitism, and early stopping.
"""
from __future__ import annotations
import time
import random
import logging
from typing import List, Dict, Tuple, Optional

from tqdm import tqdm

from core.items import Item
from core.container import Container
from core.placement import Placement
from ga.chromosome import Chromosome
from ga.population import Population
from ga.operators import GAOperators
from ga.fitness import FitnessEvaluator
from config import GENPACKConfig
from kpi.base_kpi import BaseKPI

logger = logging.getLogger(__name__)

# Fitness = 1.0 means packing solved (all items placed, no violations).
FITNESS_SOLVED = 1.0


def build_kpis(config: GENPACKConfig) -> List[BaseKPI]:
    # The GA now uses a fast hackathon-aligned score proxy in FitnessEvaluator,
    # so we no longer instantiate the legacy KPI set here.
    return []


class GenerationHistory:
    """Tracks per-generation metrics."""
    def __init__(self):
        self.best_fitness: List[float] = []
        self.mean_fitness: List[float] = []
        self.kpi_history: List[Dict[str, float]] = []
        self.runtimes: List[float] = []

    def record(self, best_f: float, mean_f: float, kpis: Dict[str, float], elapsed: float):
        self.best_fitness.append(best_f)
        self.mean_fitness.append(mean_f)
        self.kpi_history.append(kpis)
        self.runtimes.append(elapsed)


class GAEngine:
    def __init__(
        self,
        config: GENPACKConfig,
        container: Container,
        residual_items: List[Item],
        base_maxrects: "MaxRects3D",
        all_items: Dict[int, Item],
    ):
        self.config = config
        self.container = container
        self.residual_items = residual_items
        self.base_maxrects = base_maxrects
        self.all_items = all_items

        self.rng = random.Random(config.seed)

        # Build evaluator
        self.evaluator = FitnessEvaluator(
            kpis=build_kpis(config),
            config=config,
            container=container,
            base_maxrects=base_maxrects,
            all_items=all_items,
        )

        self.operators = GAOperators(
            config,
            all_items,
            container,
            base_maxrects
        )

        self.population = Population(
            size=config.pop_size,
            residual_items=residual_items,
            container=container,
            config=config,
        )

        self.history = GenerationHistory()
        self.best_chromosome: Optional[Chromosome] = None

    def run(self) -> Tuple[Chromosome, GenerationHistory]:
        if not self.residual_items:
            logger.info("No residual items — GA skipped")
            return Chromosome(), self.history

        logger.info(
            f"GA start: {len(self.residual_items)} residual items, "
            f"pop={self.config.pop_size}, gen={self.config.generations}"
        )

        t0 = time.perf_counter()
        self.population.initialize()
        self.evaluator.evaluate_batch(self.population.individuals)
        self.population.sort_by_fitness()
        self.best_chromosome = self.population.get_best().clone()

        if self.best_chromosome.fitness >= FITNESS_SOLVED:
            logger.info("Packing solved (fitness=1.0). Skipping remaining generations.")
            total_time = time.perf_counter() - t0
            self.history.record(
                self.best_chromosome.fitness,
                self.population.get_mean_fitness(),
                self.best_chromosome.kpi_scores or {},
                0.0,
            )
            return self.best_chromosome, self.history

        no_improve = 0

        pbar = tqdm(
            range(self.config.generations),
            desc="GA",
            disable=not self.config.verbose,
        )

        for gen in pbar:
            gen_start = time.perf_counter()

            pc = self.config.crossover_rate(gen)
            pm = self.config.mutation_rate(gen)

            # Preserve best chromosomes: copy top elitism_count unchanged into next generation
            elites = [c.clone() for c in self.population.individuals[: self.config.elitism_count]]

            new_individuals: List[Chromosome] = []
            pop = self.population.individuals

            while len(new_individuals) < self.config.pop_size - len(elites):
                p1 = self.operators.rank_select(pop, gen)
                p2 = self.operators.rank_select(pop, gen)
                # Ensure different parents so crossover is meaningful (avoid self-crossover)
                if len(pop) >= 2:
                    for _ in range(10):
                        if p2 is not p1:
                            break
                        p2 = self.operators.rank_select(pop, gen)

                if self.rng.random() < pc:
                    c1, c2 = self.operators.crossover(p1, p2, gen)
                else:
                    c1, c2 = p1.clone(), p2.clone()

                for child in (c1, c2):
                    if self.rng.random() < pm:
                        kpis = child.kpi_scores or {}
                        child = self.operators.mutate(
                            child, kpis, gen,
                            self.container.width, self.container.height,
                        )
                    new_individuals.append(child)

            new_individuals = new_individuals[: self.config.pop_size - len(elites)]
            self.evaluator.evaluate_batch(new_individuals)

            self.population.individuals = elites + new_individuals
            self.population.sort_by_fitness()

            # Guarantee global best is in population: replace worst if missing
            if self.best_chromosome is not None:
                best_present = any(
                    abs(c.fitness - self.best_chromosome.fitness) < 1e-9
                    for c in self.population.individuals
                )
                if not best_present:
                    self.population.individuals[-1] = self.best_chromosome.clone()
                    self.population.sort_by_fitness()

            current_best = self.population.get_best()
            gen_time = time.perf_counter() - gen_start

            self.history.record(
                current_best.fitness,
                self.population.get_mean_fitness(),
                current_best.kpi_scores,
                gen_time,
            )

            if current_best.fitness > self.best_chromosome.fitness + 1e-6:
                self.best_chromosome = current_best.clone()
                no_improve = 0
            else:
                no_improve += 1

            if self.best_chromosome.fitness >= FITNESS_SOLVED:
                logger.info(f"Packing solved (fitness={self.best_chromosome.fitness:.4f}). Stopping at gen {gen + 1}.")
                break

            if self.config.verbose and gen % self.config.log_interval == 0:
                pbar.set_postfix_str(
                    f"best={self.best_chromosome.fitness:.4f} "
                    f"mean={self.population.get_mean_fitness():.4f}"
                )

            if no_improve >= self.config.early_stop_patience:
                logger.info(f"Early stop at gen {gen}")
                break

        # Ensure returned best is in the final population (replace worst if missing)
        if self.population.individuals and self.best_chromosome is not None:
            best_in_pop = any(
                abs(c.fitness - self.best_chromosome.fitness) < 1e-9
                for c in self.population.individuals
            )
            if not best_in_pop:
                self.population.individuals[-1] = self.best_chromosome.clone()
                self.population.sort_by_fitness()

        total_time = time.perf_counter() - t0
        logger.info(f"GA done in {total_time:.2f}s — best fitness: {self.best_chromosome.fitness:.4f}")

        return self.best_chromosome, self.history
