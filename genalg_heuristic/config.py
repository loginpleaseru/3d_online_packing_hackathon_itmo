"""
GENPACK Configuration System
Two profiles: 'paper' (original paper settings) and 'hackathon' (logistics/pallet optimized).
All toggles, thresholds, and weights live here — algo code stays profile-agnostic.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional
import json


@dataclass
class GENPACKConfig:
    # ── Profile identifier ───────────────────────────────────────────────────
    profile: str = "paper"          # "paper" | "hackathon"

    # ── GA Hyperparameters ───────────────────────────────────────────────────
    pop_size: int = 100
    generations: int = 50
    elitism_count: int = 10         # top-10% preserved (paper: top 10%)

    # Adaptive crossover: linearly interpolates start→end over generations
    crossover_rate_start: float = 0.50
    crossover_rate_end: float = 0.60
    ga_window_size: int = 0         # number of items to roll back from Phase 1 for GA optimization

    # Adaptive mutation: linearly interpolates start→end over generations
    mutation_rate_start: float = 0.35
    mutation_rate_end: float = 0.175

    # Tournament selection: adaptive size as fraction of population
    tournament_frac_start: float = 0.10
    tournament_frac_end: float = 0.40

    # Early stopping
    early_stop_patience: int = 15   # generations without improvement

    # ── 3D MaxRects ──────────────────────────────────────────────────────────
    alignment_penalty: float = 0.01     # coefficient for misalignment penalty in best-fit score

    # ── KPI Weights (must sum consideration; normalised internally) ──────────
    # Paper default weights (equal-ish, coverage prioritised)
    kpi_weights: Dict[str, float] = field(default_factory=lambda: {
        "coverage":   1.0,
        "abs_den":    0.8,
        "rel_den":    0.6,
        "side_sup":   0.5,
        "surf_sup":   0.7,
        "tall_item":  0.5,
        "cog2d":      0.4,
    })

    # ── Constraints & Thresholds ─────────────────────────────────────────────
    # Support thresholds
    surf_sup_threshold: float = 0.75    # item needs ≥75% base support to count as supported
    min_support_threshold: float = 0.50 # validator: items below this are removed

    # Side support contact threshold
    side_sup_contact_threshold: float = 0.20  # face contact fraction to count as supported

    # Tall-item slenderness: item is "tall" if h > slenderness_factor * sqrt(w*d)
    tall_item_slenderness: float = 1.0

    # Weight stacking: heavier items preferred lower (penalty or hard sort)
    enable_weight_stacking: bool = False        # disabled for paper, enabled for hackathon
    weight_stacking_penalty: float = 0.2       # penalty per violation if soft constraint

    # Total weight limit enforced in validator
    enforce_weight_limit: bool = True

    # Overlap penalty coefficient in fitness
    overlap_penalty_coeff: float = 5.0

    # ── Post-Processing ───────────────────────────────────────────────────────
    compaction_steps_mm: List[int] = field(default_factory=lambda: [25, 10, 5, 1])
    enable_compaction: bool = True
    enable_fallback_placement: bool = True
    fallback_grid_size: int = 10    # NxN grid cells per face for fallback search

    # ── Voxel Grid (RelDen KPI) ───────────────────────────────────────────────
    voxel_grid_size: int = 20       # 20x20x20 grid for RelDen computation

    # ── Multi-Container ───────────────────────────────────────────────────────
    multi_container: bool = False
    max_containers: int = 10

    # ── Randomness ───────────────────────────────────────────────────────────
    seed: Optional[int] = 42        # None = non-deterministic

    # ── Output ───────────────────────────────────────────────────────────────
    output_dir: str = "output"
    save_visualization: bool = True
    save_json: bool = True
    log_interval: int = 5           # log every N generations
    verbose: bool = True

    # ── Islands ───────────────────────────────────────────────────────────────
    islands: int = 1
    migration_interval: int = 10
    migration_size: int = 3

    # ── Torch Acceleration ───────────────────────────────────────────────────
    use_torch: bool = True          # set False to force numpy

    def get_adaptive_rate(self, start: float, end: float, generation: int) -> float:
        """Linear interpolation between start and end over generations."""
        t = min(1.0, generation / max(1, self.generations - 1))
        return start + t * (end - start)

    def crossover_rate(self, generation: int) -> float:
        return self.get_adaptive_rate(self.crossover_rate_start, self.crossover_rate_end, generation)

    def mutation_rate(self, generation: int) -> float:
        return self.get_adaptive_rate(self.mutation_rate_start, self.mutation_rate_end, generation)

    def tournament_size(self, pop_size: int, generation: int) -> int:
        frac = self.get_adaptive_rate(self.tournament_frac_start, self.tournament_frac_end, generation)
        return max(2, int(frac * pop_size))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "GENPACKConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @classmethod
    def paper(cls) -> "GENPACKConfig":
        """Exact paper settings."""
        return cls(
            profile="paper",
            pop_size=100,
            generations=100,
            elitism_count=10,
            early_stop_patience=40,
            enable_weight_stacking=False,
            enforce_weight_limit=True,
            kpi_weights={
                "coverage":   1.1,
                "abs_den":    0.8,
                "rel_den":    0.6,
                "side_sup":   0.5,
                "surf_sup":   0.7,
                "tall_item":  0.5,
                "cog2d":      0.4,
            },
        )

    @classmethod
    def hackathon(cls) -> "GENPACKConfig":
        """Logistics/pallet optimized settings."""
        return cls(
            profile="hackathon",
            pop_size=300,                   # high-density search
            generations=150,                # deep evolution
            elitism_count=20,               # keep 20 best chromosomes
            early_stop_patience=60,         # don't give up early
            ga_window_size=5,              # re-optimize more items (Phase 1 rollback)
            # Mutation aggressiveness
            mutation_rate_start=0.50,       # explore wildly at start
            mutation_rate_end=0.20,         # refined search at end
            # Hackathon: balance and stability are critical for pallets
            enable_weight_stacking=True,    # heavier items must go lower
            enforce_weight_limit=True,
            surf_sup_threshold=0.75,        # strict base support
            min_support_threshold=0.50,
            kpi_weights={
                "coverage":   1.3,   # packing as many items as possible is primary goal
                "abs_den":    0.9,   # high density important for logistics
                "rel_den":    0.7,
                "side_sup":   0.7,
                "surf_sup":   0.9,   # stability critical for pallet transport
                "tall_item":  0.7,   # tall items especially dangerous on pallets
                "cog2d":      0.9,   # balance critical: pallet must not tip
            },
        )

    @classmethod
    def from_profile(cls, profile: str) -> "GENPACKConfig":
        if profile == "hackathon":
            return cls.hackathon()
        return cls.paper()


def load_config(path: str) -> GENPACKConfig:
    with open(path) as f:
        return GENPACKConfig.from_dict(json.load(f))
