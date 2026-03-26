from __future__ import annotations

import argparse
import json
from statistics import mean
from typing import Any, Dict, List

from hackathon.generator import GeneratorConfig, generate_case, strip_generator_metadata
from hackathon.solver import SolverConfig, solve_request
from hackathon.validator import evaluate_solution


def _overlap(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def _assert_stackable(request: Dict[str, Any], response: Dict[str, Any]) -> None:
    placements = response.get("placements", [])
    box_meta = {box["sku_id"]: box for box in request["boxes"]}
    for base in placements:
        if box_meta[base["sku_id"]]["stackable"]:
            continue
        bx0 = base["position"]["x_mm"]
        by0 = base["position"]["y_mm"]
        bz1 = base["position"]["z_mm"] + base["dimensions_placed"]["height_mm"]
        bx1 = bx0 + base["dimensions_placed"]["length_mm"]
        by1 = by0 + base["dimensions_placed"]["width_mm"]
        for other in placements:
            if other is base:
                continue
            ox0 = other["position"]["x_mm"]
            oy0 = other["position"]["y_mm"]
            oz0 = other["position"]["z_mm"]
            ox1 = ox0 + other["dimensions_placed"]["length_mm"]
            oy1 = oy0 + other["dimensions_placed"]["width_mm"]
            if oz0 >= bz1 and _overlap(bx0, bx1, ox0, ox1) > 0 and _overlap(by0, by1, oy0, oy1) > 0:
                raise AssertionError(f"stackable violation above {base['sku_id']}")


def run_regression(
    *,
    num_cases: int,
    seed: int,
    generator_config: GeneratorConfig,
    solver_config: SolverConfig,
) -> Dict[str, Any]:
    fill_ratios: List[float] = []
    scores: List[float] = []
    solve_times: List[int] = []

    for offset in range(num_cases):
        generated = generate_case(f"regression_case_{offset:03d}", seed=seed + offset, config=generator_config)
        request = strip_generator_metadata(generated)
        ground_truth = generated["_generator_metadata"]["ground_truth_response"]
        fill_ratios.append(generated["_generator_metadata"]["fill_ratio"])

        gt_validation = evaluate_solution(request, ground_truth)
        if not gt_validation.get("valid", False):
            raise AssertionError(f"ground truth invalid: {gt_validation}")

        result = solve_request(request, config=solver_config)
        if not result.complete:
            raise AssertionError(f"solver incomplete for {request['task_id']}: {result.validation}")
        if not result.validation.get("valid", False):
            raise AssertionError(f"solver invalid for {request['task_id']}: {result.validation}")
        _assert_stackable(request, result.response)

        scores.append(float(result.validation["final_score"]))
        solve_times.append(int(result.elapsed_ms))

    summary = {
        "num_cases": num_cases,
        "seed": seed,
        "avg_fill_ratio": mean(fill_ratios) if fill_ratios else 0.0,
        "avg_final_score": mean(scores) if scores else 0.0,
        "avg_solve_time_ms": mean(solve_times) if solve_times else 0.0,
    }

    if summary["avg_fill_ratio"] < generator_config.target_fill_low:
        raise AssertionError(
            f"average fill ratio too low: {summary['avg_fill_ratio']:.4f} < {generator_config.target_fill_low:.4f}"
        )
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run hackathon generator/solver regressions.")
    parser.add_argument("--num-cases", type=int, default=10)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--min-items", type=int, default=10)
    parser.add_argument("--max-items", type=int, default=18)
    parser.add_argument("--min-size-mm", type=int, default=80)
    parser.add_argument("--max-gap-mm", type=int, default=24)
    parser.add_argument("--time-limit-s", type=float, default=8.0)
    parser.add_argument("--beam-width", type=int, default=6)
    parser.add_argument("--topk-items", type=int, default=4)
    parser.add_argument("--topk-moves", type=int, default=12)
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    summary = run_regression(
        num_cases=args.num_cases,
        seed=args.seed,
        generator_config=GeneratorConfig(
            min_items=args.min_items,
            max_items=args.max_items,
            min_size_mm=args.min_size_mm,
            max_gap_mm=args.max_gap_mm,
        ),
        solver_config=SolverConfig(
            time_limit_s=args.time_limit_s,
            beam_width=args.beam_width,
            topk_items=args.topk_items,
            topk_moves=args.topk_moves,
        ),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
