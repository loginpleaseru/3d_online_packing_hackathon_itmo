from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List

from hackathon.generator import GeneratorConfig, generate_case, strip_generator_metadata
from hackathon.solver import SolverConfig, solve_request
from hackathon.validator import evaluate_solution
from hackathon.visualize import save_visualization


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def run_batch(
    output_dir: Path,
    *,
    num_cases: int,
    seed: int,
    generator_config: GeneratorConfig,
    solver_config: SolverConfig,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    case_summaries: List[Dict[str, Any]] = []

    for offset in range(num_cases):
        task_id = f"generated_case_{offset:03d}"
        case_dir = output_dir / task_id
        generated = generate_case(task_id, seed=seed + offset, config=generator_config)
        request = strip_generator_metadata(generated)
        ground_truth = generated["_generator_metadata"]

        _write_json(case_dir / "request.json", request)
        _write_json(case_dir / "generator_metadata.json", ground_truth)
        _write_json(case_dir / "ground_truth_response.json", ground_truth["ground_truth_response"])
        ground_truth_validation = evaluate_solution(request, ground_truth["ground_truth_response"])
        _write_json(case_dir / "ground_truth_validation.json", ground_truth_validation)
        save_visualization(
            request=request,
            response=ground_truth["ground_truth_response"],
            validation=ground_truth_validation,
            output_path=case_dir / "ground_truth_visualization.png",
            title=f"{task_id} | ground truth",
            extra_lines=[
                f"generated_fill_ratio: {ground_truth['fill_ratio']:.4f}",
                "layout: oracle_from_generator_metadata",
            ],
        )

        solve_result = solve_request(request, config=solver_config)
        _write_json(case_dir / "response.json", solve_result.response)
        _write_json(case_dir / "validation.json", solve_result.validation)
        _write_json(case_dir / "solver_metrics.json", solve_result.metrics)
        save_visualization(
            request=request,
            response=solve_result.response,
            validation=solve_result.validation,
            output_path=case_dir / "visualization.png",
            title=f"{task_id} | solver",
            extra_lines=[
                f"generated_fill_ratio: {ground_truth['fill_ratio']:.4f}",
                "layout: solver_prediction",
            ],
        )

        case_summaries.append(
            {
                "task_id": task_id,
                "generated_fill_ratio": ground_truth["fill_ratio"],
                "num_boxes": len(request["boxes"]),
                "ground_truth_score": ground_truth_validation.get("final_score", 0.0)
                if ground_truth_validation.get("valid", False)
                else 0.0,
                "complete": solve_result.complete,
                "valid": solve_result.validation.get("valid", False),
                "final_score": solve_result.validation.get("final_score", 0.0)
                if solve_result.validation.get("valid", False)
                else 0.0,
                "solve_time_ms": solve_result.elapsed_ms,
                "placed_items": len(solve_result.response.get("placements", [])),
            }
        )

    summary = {
        "num_cases": num_cases,
        "seed": seed,
        "avg_generated_fill_ratio": mean(item["generated_fill_ratio"] for item in case_summaries) if case_summaries else 0.0,
        "avg_final_score": mean(item["final_score"] for item in case_summaries) if case_summaries else 0.0,
        "avg_solve_time_ms": mean(item["solve_time_ms"] for item in case_summaries) if case_summaries else 0.0,
        "all_valid": all(item["valid"] for item in case_summaries),
        "all_complete": all(item["complete"] for item in case_summaries),
        "cases": case_summaries,
    }
    _write_json(output_dir / "summary.json", summary)
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate, solve, validate, and visualize hackathon cases.")
    parser.add_argument("--output-dir", type=Path, default=Path("hackathon/artifacts"))
    parser.add_argument("--num-cases", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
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
    summary = run_batch(
        args.output_dir,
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
