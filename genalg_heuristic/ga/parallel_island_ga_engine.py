# ga/ga_engine_island.py
from __future__ import annotations
import time
import random
import logging
from typing import List, Dict, Optional, Tuple
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

from tqdm import tqdm
from ga.gene_chromosome import Chromosome
from ga.ga_engine import GenerationHistory
from ga.population import Population
from ga.gene_operators import GAOperators
from ga.fitness import FitnessEvaluator
from core.container import Container
from core.items import Item
from config import GENPACKConfig

logger = logging.getLogger(__name__)

# Fitness threshold: 1.0 means packing solved (all items placed, no violations).
FITNESS_SOLVED = 1.0


class IslandGAEngine:
    """Single GA engine for one island."""

    def __init__(
        self,
        config: GENPACKConfig,
        container: Container,
        residual_items: List[Item],
        base_maxrects,
        all_items: Dict[int, Item],
        seed: Optional[int] = None,
    ):
        self.config = config
        self.container = container
        self.residual_items = residual_items
        self.base_maxrects = base_maxrects
        self.all_items = all_items
        self.seed = seed or config.seed
        self.rng = random.Random(self.seed)

        self.evaluator = FitnessEvaluator(
            kpis=[],
            config=config,
            container=container,
            base_maxrects=base_maxrects,
            all_items=all_items,
        )

        self.operators = GAOperators(config, all_items, container, base_maxrects)
        self.population = Population(config.pop_size, residual_items, container, config)
        self.history: List[float] = []

        self.best_chromosome: Optional[Chromosome] = None

    def run(self, generations: Optional[int] = None) -> Chromosome:
        generations = generations or self.config.generations
        # In parallel mode we run short rounds (migration_interval gens). Early stop
        # only triggers if patience <= generations in this round, so cap it per round.
        effective_patience = min(self.config.early_stop_patience, generations)

        self.population.initialize()
        self.evaluator.evaluate_batch(self.population.individuals)
        self.population.sort_by_fitness()
        self.best_chromosome = self.population.get_best().clone()
        if self.best_chromosome.fitness >= FITNESS_SOLVED:
            return self.best_chromosome

        no_improve = 0
        for gen in range(generations):
            elites = [c.clone() for c in self.population.individuals[: self.config.elitism_count]]
            new_individuals: List[Chromosome] = []
            pop = self.population.individuals

            while len(new_individuals) < self.config.pop_size - len(elites):
                p1 = self.operators.rank_select(pop, gen)
                p2 = self.operators.rank_select(pop, gen)
                if len(pop) >= 2:
                    for _ in range(10):
                        if p2 is not p1:
                            break
                        p2 = self.operators.rank_select(pop, gen)

                if self.rng.random() < self.config.crossover_rate(gen):
                    c1, c2 = self.operators.crossover(p1, p2, gen)
                else:
                    c1, c2 = p1.clone(), p2.clone()

                for child in (c1, c2):
                    if self.rng.random() < self.config.mutation_rate(gen):
                        child = self.operators.mutate(child, child.kpi_scores or {}, gen,
                                                      self.container.width, self.container.height)
                    new_individuals.append(child)

            new_individuals = new_individuals[: self.config.pop_size - len(elites)]
            self.evaluator.evaluate_batch(new_individuals)

            self.population.individuals = elites + new_individuals
            self.population.sort_by_fitness()
            current_best = self.population.get_best()

            if current_best.fitness > self.best_chromosome.fitness + 1e-6:
                self.best_chromosome = current_best.clone()
                no_improve = 0
            else:
                no_improve += 1

            if no_improve >= effective_patience:
                break
            # Perfect packing: no need to keep evolving
            if self.best_chromosome.fitness >= FITNESS_SOLVED:
                break

        return self.best_chromosome

class ParallelIslandsGA:
    """Parallel islands GA with periodic migration."""

    def __init__(
        self,
        config: GENPACKConfig,
        container: Container,
        residual_items: List[Item],
        base_maxrects,
        all_items: dict,
    ):
        self.num_islands = config.islands
        self.migration_interval = config.migration_interval
        self.migration_fraction = config.migration_size / config.pop_size
        self.config = config
        self.container = container
        self.residual_items = residual_items
        self.base_maxrects = base_maxrects
        self.all_items = all_items

        self.islands: List[IslandGAEngine] = [
            IslandGAEngine(config, container, residual_items, base_maxrects, all_items, seed=config.seed + i)
            for i in range(config.islands)
        ]
        self._process_executor_failed = False
        n_rounds = (self.config.generations + self.migration_interval - 1) // self.migration_interval
        evals_per_round = self.config.pop_size * self.migration_interval * self.num_islands
        # Use processes for real parallelism (threads are GIL-bound and don't speed up CPU work).
        self._use_processes = getattr(self.config, "ga_use_processes", True)
        logger.info(
            f"Parallel islands GA: {self.num_islands} islands, "
            f"{self.config.pop_size} individuals/island, "
            f"migration every {self.migration_interval} generations → {n_rounds} rounds. "
            f"Roughly ~{evals_per_round} fitness evals per round. "
            f"Using {'processes' if self._use_processes else 'threads'} (processes = real multi-core speedup)."
        )

    def run(self) -> Tuple[Chromosome, GenerationHistory]:
        generations_per_island = self.migration_interval
        best_overall: Optional[Chromosome] = None
        history = GenerationHistory()
        t0 = time.perf_counter()

        for round_idx, gen_start in enumerate(range(0, self.config.generations, generations_per_island)):
            round_t0 = time.perf_counter()
            # Run each island in parallel. Use processes so we get real multi-core speedup
            # (threads are blocked by Python's GIL and run effectively one-at-a-time for CPU work).
            results = self._run_round_parallel(generations_per_island)

            round_elapsed = time.perf_counter() - round_t0
            # Find best overall
            best_island = max(results, key=lambda c: c.fitness)
            mean_fitness = sum(c.fitness for c in results) / len(results)
            if best_overall is None or best_island.fitness > best_overall.fitness:
                best_overall = best_island.clone()
                logger.info(
                    f"  Round {round_idx + 1}/{((self.config.generations + self.migration_interval - 1) // self.migration_interval)}: "
                    f"best fitness {best_overall.fitness:.4f} (new best), mean island {mean_fitness:.4f}, "
                    f"round time {round_elapsed:.2f}s"
                )
            else:
                logger.info(
                    f"  Round {round_idx + 1}/{((self.config.generations + self.migration_interval - 1) // self.migration_interval)}: "
                    f"best fitness {best_overall.fitness:.4f}, mean island {mean_fitness:.4f}, "
                    f"round time {round_elapsed:.2f}s"
                )
            history.record(
                best_overall.fitness,
                mean_fitness,
                best_overall.kpi_scores or {},
                round_elapsed,
            )
            # Perfect packing found: stop all islands
            if best_overall.fitness >= FITNESS_SOLVED:
                logger.info(
                    f"Packing solved (fitness={best_overall.fitness:.4f}). Stopping after round {round_idx + 1}."
                )
                break
            # Migration: exchange top individuals between islands
            self._migrate()

        total_elapsed = time.perf_counter() - t0
        if hasattr(self, "_process_executor_failed") and self._process_executor_failed:
            logger.warning(
                "Islands ran in threads (GIL-bound). For real speedup set ga_use_processes=True "
                "and ensure all GA state is picklable, or use fewer islands."
            )
        logger.info(
            f"Parallel islands GA finished in {total_elapsed:.2f}s — "
            f"best fitness: {best_overall.fitness:.4f}"
        )
        return best_overall, history

    def _run_round_parallel(self, generations_per_island: int) -> List[Chromosome]:
        """Run one round of island evolution in parallel. Prefer processes (real parallelism)."""
        if self._use_processes:
            try:
                with ProcessPoolExecutor(max_workers=self.num_islands) as executor:
                    futures = [
                        executor.submit(island.run, generations_per_island)
                        for island in self.islands
                    ]
                    return [f.result() for f in futures]
            except Exception as e:
                logger.warning(
                    "ProcessPoolExecutor failed (%s). Falling back to threads (no multi-core speedup).",
                    e,
                )
                self._use_processes = False
                self._process_executor_failed = True
        # Thread fallback: runs under GIL, so little/no speedup over sequential
        with ThreadPoolExecutor(max_workers=self.num_islands) as executor:
            futures = [
                executor.submit(island.run, generations_per_island)
                for island in self.islands
            ]
            return [f.result() for f in futures]

    def _migrate(self):
        """Exchange top individuals between islands."""
        migrants_per_island = max(1, int(self.config.pop_size * self.migration_fraction))
        migrants_lists: List[List[Chromosome]] = []

        for island in self.islands:
            island.population.sort_by_fitness()
            migrants = [c.clone() for c in island.population.individuals[:migrants_per_island]]
            migrants_lists.append(migrants)

        # Round-robin migration
        for i, island in enumerate(self.islands):
            source_idx = (i - 1) % self.num_islands
            incoming = migrants_lists[source_idx]
            island.population.individuals[-migrants_per_island:] = incoming