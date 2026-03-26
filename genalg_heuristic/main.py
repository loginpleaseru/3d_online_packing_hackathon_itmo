"""
GENPACK Main Pipeline
=====================
Orchestrates the full 3-phase GENPACK pipeline:
  Phase 1: 3D MaxRects constructive heuristic
  Phase 2: KPI-guided Genetic Algorithm
  Phase 3: Post-processing (compaction, fallback, validation)
Usage:
  python main.py --input data/example_input.json [--profile paper|hackathon]
                 [--output output/result.json] [--no-viz] [--benchmark]
"""
from __future__ import annotations
import argparse
import json
import logging
import os
import sys
import time
from typing import Dict, List, Optional, Tuple
from tabulate import tabulate
from config import GENPACKConfig, load_config
from core.items import Item, expand_items
from core.container import Container
from core.placement import Placement
from heuristics.maxrects3d import MaxRects3D
from ga.ga_engine import GAEngine
from postprocess.compactor import compact, fallback_place
from postprocess.validator import validate
from visualization.plot3d import visualize
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("genpack.main")
# ── I/O ───────────────────────────────────────────────────────────────────────
def load_input(path: str) -> Tuple[Container, List[Item], GENPACKConfig]:
    with open(path) as f:
        data = json.load(f)
    container = Container.from_dict(data["container"])
    items = expand_items(data["items"])
    cfg_data = data.get("config", {})
    profile = cfg_data.pop("profile", "hackathon")
    config = GENPACKConfig.from_profile(profile)
    # Override any keys from file config
    for k, v in cfg_data.items():
        if hasattr(config, k):
            setattr(config, k, v)
    # Allow inline kpi_weights override
    if "kpi_weights" in cfg_data:
        config.kpi_weights = cfg_data["kpi_weights"]
    return container, items, config
def check_item_feasibility(items: List[Item], container: Container) -> Tuple[List[Item], List[Item]]:
    """
    Filter items that physically cannot fit in the container in any of their allowed rotations.
    """
    from core.geometry import get_rotations
    feasible, impossible = [], []
    for it in items:
        # Check if any allowed rotation fits inside (W, H, D)
        rots = get_rotations(it.width, it.height, it.depth, it.allowed_rotations)
        can_fit = any(w <= container.width + 1e-6 and h <= container.height + 1e-6 and d <= container.depth + 1e-6 
                      for _, w, h, d in rots)
        if can_fit:
            feasible.append(it)
        else:
            impossible.append(it)
    return feasible, impossible
def build_output(
    container: Container,
    placements: List[Placement],
    all_items: Dict[int, Item],
    kpi_scores: Dict[str, float],
    fitness: float,
    unpacked_ids: List[int],
    runtime: float,
) -> dict:
    return {
        "container": container.to_dict(),
        "placements": [p.to_dict() for p in placements],
        "kpis": kpi_scores,
        "fitness": fitness,
        "summary": {
            "total_items": len(all_items),
            "packed": len(placements),
            "unpacked": unpacked_ids,
            "utilization": sum(p.volume() for p in placements) / container.volume(),
            "runtime_s": round(runtime, 3),
        },
    }
def save_output(result: dict, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info(f"Output saved: {path}")
def print_report(
    placements: List[Placement],
    container: Container,
    kpi_scores: Dict[str, float],
    validation_report: dict,
    runtime: float,
):
    print("\n" + "=" * 60)
    print("  GENPACK — Packing Report")
    print("=" * 60)
    packed_vol = sum(p.volume() for p in placements)
    util = 100 * packed_vol / container.volume()
    total_w = sum(p.weight for p in placements)
    print(f"  Items packed       : {len(placements)}")
    print(f"  Volume utilization : {util:.1f}%")
    print(f"  Total weight       : {total_w:.1f} kg / {container.max_weight:.1f} kg max")
    print(f"  Runtime            : {runtime:.2f}s")
    print()
    # KPI table
    kpi_rows = [[k.upper(), f"{v:.4f}"] for k, v in kpi_scores.items()]
    print(tabulate(kpi_rows, headers=["KPI", "Score"], tablefmt="rounded_outline"))
    # Validation
    if validation_report.get("n_removed", 0) > 0:
        print(f"\n⚠  Validator removed {validation_report['n_removed']} items")
    else:
        print("\n✓  Validation passed (0 items removed)")
    print("=" * 60 + "\n")
# ── Single-Container Pipeline ─────────────────────────────────────────────────
def run_single(
    container: Container,
    items: List[Item],
    config: GENPACKConfig,
    output_dir: str = "output",
    container_id: int = 0,
) -> dict:
    t0 = time.perf_counter()
    all_items: Dict[int, Item] = {it.id: it for it in items}

    def _candidate_score(pls: List[Placement]) -> tuple:
        # Prioritise coverage first, then packed volume as a tie-breaker.
        packed_ids = {p.item_id for p in pls}
        packed_count = len(packed_ids)
        packed_vol = sum(p.volume() for p in pls)
        return packed_count, packed_vol
    # ── Phase 1: MaxRects ────────────────────────────────────────────────────
    logger.info("=== Phase 1: 3D MaxRects ===")
    maxrects = MaxRects3D(container, config)
    fixed_placements, residual_items = maxrects.pack(items)
    logger.info(f"Phase 1 done: {len(fixed_placements)} placed, {len(residual_items)} residual")
    if config.save_visualization:
        suffix = f"_container{container_id}" if config.multi_container else ""
        viz_p1_path = os.path.join(output_dir, f"phase1_maxrects{suffix}_viz.html")
        visualize(
            container, fixed_placements,
            output_path=viz_p1_path,
            title=f"MaxRects3D Output (Phase 1) - Bin {container_id}",
            save_png=False
        )
    # ── Phase 2: Genetic Algorithm ───────────────────────────────────────────
    best_kpis: Dict[str, float] = {}
    best_fitness = 0.0
    if residual_items or config.ga_window_size > 0:
        logger.info("=== Phase 2: Genetic Algorithm ===")
        # Phase 2: Genetic Algorithm (Optimization)
        # Take an adaptive window of Phase 1 items so the GA can re-optimise
        # enough greedy decisions without always rolling back the whole layout.
        base_window = max(0, int(config.ga_window_size))
        if base_window > 0 and fixed_placements:
            residual_ratio = len(residual_items) / max(1, len(items))
            # Scale window size between 0.5× and 1.5× based on how many items
            # are still problematic after Phase 1.
            scale = min(1.5, max(0.5, 0.5 + residual_ratio))
            win = int(round(base_window * scale))
            win = max(1, min(win, len(fixed_placements)))
            p1_subset = fixed_placements[-win:]
        else:
            p1_subset = []

        p1_remainder = fixed_placements[:-len(p1_subset)] if p1_subset else fixed_placements
        
        # Roll back MaxRects to before the window
        maxrects_pre_window = MaxRects3D(container, config)
        for p in p1_remainder:
            full_item = all_items[p.item_id]
            maxrects_pre_window._try_place(full_item, fixed_rotation=p.rotation)
        ga_pool = [all_items[p.item_id] for p in p1_subset] + residual_items
        
        ga_engine = GAEngine(config, container, ga_pool, maxrects_pre_window, all_items)
        best_chrom, history = ga_engine.run()
        ga_placements, ga_unpacked = best_chrom.decode(
            base_maxrects=maxrects_pre_window, # Changed from maxrects to maxrects_pre_window
            all_items_dict=all_items,
        )
        ga_placements = [p for p in ga_placements if container.inside_bounds(p)]
        best_kpis = best_chrom.kpi_scores
        best_fitness = best_chrom.fitness
        # Plot fitness evolution if available
        _save_fitness_plot(history, output_dir)
    else:
        logger.info("No residual items — GA phase skipped")
        p1_remainder = fixed_placements
        ga_placements = []
        ga_unpacked = []
    # Merge placements: only the part before the GA window plus the optimized GA output.
    # If GA regresses coverage/volume versus pure Phase 1, keep the Phase 1 solution.
    ga_merged = p1_remainder + ga_placements
    if _candidate_score(ga_merged) >= _candidate_score(fixed_placements):
        merged = ga_merged
    else:
        logger.info(
            "GA candidate regressed against Phase 1; keeping pure MaxRects result"
        )
        merged = fixed_placements
    # ── Phase 3: Post-Processing ─────────────────────────────────────────────
    logger.info("=== Phase 3: Post-Processing ===")
    # Collect unplaced items for fallback
    placed_ids = {p.item_id for p in merged}
    unplaced_items = [it for it in items if it.id not in placed_ids]
    # Compact
    merged = compact(merged, container, config)
    # Fallback placement
    merged, still_unplaced = fallback_place(unplaced_items, merged, container, config)
    # Validate
    valid_placements, removed_ids, val_report = validate(merged, container, config, all_items)
    # Lightweight reporting metrics only. Legacy KPI recomputation was expensive
    # and not used by the hackathon objective.
    packed_vol = sum(p.volume() for p in valid_placements)
    packed_weight = sum(p.weight for p in valid_placements)
    final_kpis: Dict[str, float] = {
        "volume_utilization": packed_vol / container.volume() if container.volume() > 0 else 0.0,
        "item_coverage": len(valid_placements) / len(all_items) if all_items else 0.0,
        "weight_utilization": packed_weight / container.max_weight if container.max_weight not in (0, float("inf")) else 0.0,
    }
    runtime = time.perf_counter() - t0
    unpacked_ids = [it.id for it in still_unplaced] + removed_ids
    print_report(valid_placements, container, final_kpis, val_report, runtime)
    return build_output(
        container, valid_placements, all_items,
        final_kpis, best_fitness, unpacked_ids, runtime,
    )
def _save_fitness_plot(history, output_dir: str):
    """Save a simple matplotlib fitness evolution plot."""
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(history.best_fitness, label="Best fitness", linewidth=2)
        ax.plot(history.mean_fitness, label="Mean fitness", linestyle="--", alpha=0.7)
        ax.set_xlabel("Generation")
        ax.set_ylabel("Fitness")
        ax.set_title("GA Fitness Evolution")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        path = os.path.join(output_dir, "fitness_evolution.png")
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(path, dpi=150)
        plt.close()
        logger.info(f"Fitness plot saved: {path}")
    except Exception as e:
        logger.debug(f"Fitness plot skipped: {e}")
# ── Multi-Container Pipeline ──────────────────────────────────────────────────
def run_multi(
    container_spec: Container,
    items: List[Item],
    config: GENPACKConfig,
    output_dir: str = "output",
) -> List[dict]:
    """
    Distribute items across multiple containers (minimise container count).
    Each container runs a full single-container GENPACK pipeline.
    """
    feasible, impossible = check_item_feasibility(items, container_spec)
    if impossible:
        logger.warning(f"Skipping {len(impossible)} items because they cannot fit in any allowed rotation: "
                       f"{[it.id for it in impossible]}")
    remaining = list(feasible)
    container_results = []
    container_id = 0
    while remaining and container_id < config.max_containers:
        logger.info(f"--- Multi-container: packing container {container_id} ---")
        result = run_single(container_spec, remaining, config, output_dir, container_id=container_id)
        
        # If we didn't pack anything in this container, stop to avoid infinite loop of empty bins
        if not result["placements"]:
            logger.error(f"Could not pack any more items into container {container_id}. Stopping.")
            break
        container_results.append({**result, "container_id": container_id})
        # Remove packed items from remaining
        packed_ids = {p["item_id"] for p in result["placements"]}
        remaining = [it for it in remaining if it.id not in packed_ids]
        container_id += 1
        if not remaining:
            break
    if remaining:
        logger.warning(f"Multi-container: {len(remaining)} items could not be packed in "
                       f"{container_id} containers")
    if config.save_visualization:
        try:
            from visualization.plot3d import visualize_multi_side_by_side
            viz_data = []
            for res in container_results:
                pls = [Placement.from_dict(p) for p in res["placements"]]
                viz_data.append((container_spec, pls))
            
            multi_path = os.path.join(output_dir, "multi_bin_visualization.html")
            visualize_multi_side_by_side(viz_data, output_path=multi_path)
        except Exception as e:
            logger.warning(f"Could not generate multi-bin visualization: {e}")
    return container_results
# ── CLI Entry Point ───────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="GENPACK — KPI-Guided 3D Bin Packing Optimizer"
    )
    parser.add_argument("--input", "-i", required=True, help="Path to input JSON")
    parser.add_argument(
        "--profile", "-p", choices=["paper", "hackathon"],
        help="Override config profile"
    )
    parser.add_argument("--output", "-o", default="output", help="Output directory or JSON path")
    parser.add_argument("--no-viz", action="store_true", help="Skip visualization")
    parser.add_argument("--benchmark", action="store_true", help="Print timing breakdown")
    parser.add_argument("--seed", type=int, help="Override random seed")
    args = parser.parse_args()
    # Load
    container, items, config = load_input(args.input)
    # Determine output directory and base filename
    output_path = args.output
    if output_path.endswith(".json"):
        output_dir = os.path.dirname(output_path) or "output"
        output_base = os.path.basename(output_path).replace(".json", "")
    else:
        # Use as directory
        output_dir = output_path
        output_base = "result"
    
    config.output_dir = output_dir
    os.makedirs(output_dir, exist_ok=True)
    # Overrides
    if args.profile:
        # User requested a specific profile via CLI
        cli_cfg = GENPACKConfig.from_profile(args.profile)
        # Reapply per-user overrides from JSON file over the CLI profile
        with open(args.input) as f:
            file_cfg_data = json.load(f).get("config", {})
        file_cfg_data.pop("profile", None)
        for k, v in file_cfg_data.items():
            if hasattr(cli_cfg, k):
                setattr(cli_cfg, k, v)
        if "kpi_weights" in file_cfg_data:
            cli_cfg.kpi_weights = file_cfg_data["kpi_weights"]
        config = cli_cfg
    if args.seed is not None:
        config.seed = args.seed
    logger.info(f"Profile: {config.profile} | Items: {len(items)} | "
                f"Container: {container.width}×{container.height}×{container.depth}mm")
    # Check torch
    if config.use_torch:
        try:
            import torch
            if torch.cuda.is_available():
                logger.info(f"Torch GPU: {torch.cuda.get_device_name(0)}")
            else:
                logger.info("Torch available (CPU only — no GPU found)")
        except ImportError:
            logger.warning("Torch not available — falling back to NumPy")
            config.use_torch = False
    # Run pipeline
    t0 = time.perf_counter()
    if config.multi_container:
        results = run_multi(container, items, config, output_dir)
        # Save each
        for i, res in enumerate(results):
            out_path = os.path.join(output_dir, f"{output_base}_container{i}.json")
            save_output(res, out_path)
            if not args.no_viz and config.save_visualization:
                viz_path = out_path.replace(".json", "_viz.html")
                visualize(
                    container, [Placement.from_dict(p) for p in res["placements"]],
                    kpi_scores=res["kpis"],
                    output_path=viz_path,
                    title=f"GENPACK Solution — Container {i}",
                )
        total_packed = sum(len(r["placements"]) for r in results)
        logger.info(f"Multi-container done: {len(results)} containers, {total_packed} items packed")
    else:
        result = run_single(container, items, config, output_dir)
        out_path = os.path.join(output_dir, f"{output_base}.json")
        save_output(result, out_path)
        if not args.no_viz and config.save_visualization:
            viz_path = out_path.replace(".json", "_viz.html")
            visualize(
                container,
                [Placement.from_dict(p) for p in result["placements"]],
                kpi_scores=result["kpis"],
                output_path=viz_path,
                title="GENPACK 3D Packing Solution",
            )
    total_time = time.perf_counter() - t0
    if args.benchmark:
        print(f"\n[Benchmark] Total wall time: {total_time:.3f}s")
if __name__ == "__main__":
    main()