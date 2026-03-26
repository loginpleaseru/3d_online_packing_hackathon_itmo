from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List

from hackathon.solver import SolverConfig, solve_request
from hackathon.validator import evaluate_solution
from hackathon.visualize import save_visualization


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def solve_batch(
    cases_dir: Path,
    *,
    output_dir: Path,
    solver_config: SolverConfig,
) -> Dict[str, Any]:
    """
    Run the solver on previously generated requests.

    Reads cases from `cases_dir` and writes all solver outputs into
    a separate `output_dir`, mirroring the case subdirectory structure.
    """
    cases_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    case_summaries: List[Dict[str, Any]] = []

    # Iterate over subdirectories that contain request.json
    for case_dir in sorted([p for p in cases_dir.iterdir() if p.is_dir()]):
        request_path = case_dir / "request.json"
        if not request_path.is_file():
            continue

        request = _load_json(request_path)
        task_id = request.get("task_id", case_dir.name)

        out_case_dir = output_dir / case_dir.name
        out_case_dir.mkdir(parents=True, exist_ok=True)

        generator_metadata_path = case_dir / "generator_metadata.json"
        generator_metadata: Dict[str, Any] = {}
        if generator_metadata_path.is_file():
            generator_metadata = _load_json(generator_metadata_path)

        ground_truth_validation_path = case_dir / "ground_truth_validation.json"
        ground_truth_validation: Dict[str, Any] = {}
        if ground_truth_validation_path.is_file():
            ground_truth_validation = _load_json(ground_truth_validation_path)

        solve_result = solve_request(request, config=solver_config)
        _write_json(out_case_dir / "response.json", solve_result.response)
        _write_json(out_case_dir / "validation.json", solve_result.validation)
        _write_json(out_case_dir / "solver_metrics.json", solve_result.metrics)

        save_visualization(
            request=request,
            response=solve_result.response,
            validation=solve_result.validation,
            output_path=out_case_dir / "visualization.png",
            title=f"{task_id} | solver",
            extra_lines=[
                f"generated_fill_ratio: {float(generator_metadata.get('fill_ratio', 0.0)):.4f}",
                "layout: solver_prediction",
            ],
        )

        case_summaries.append(
            {
                "task_id": task_id,
                "generated_fill_ratio": float(generator_metadata.get("fill_ratio", 0.0)),
                "num_boxes": len(request.get("boxes", [])),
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
        "num_cases": len(case_summaries),
        "avg_generated_fill_ratio": mean(item["generated_fill_ratio"] for item in case_summaries) if case_summaries else 0.0,
        "avg_final_score": mean(item["final_score"] for item in case_summaries) if case_summaries else 0.0,
        "avg_solve_time_ms": mean(item["solve_time_ms"] for item in case_summaries) if case_summaries else 0.0,
        "all_valid": all(item["valid"] for item in case_summaries) if case_summaries else True,
        "all_complete": all(item["complete"] for item in case_summaries) if case_summaries else True,
        "cases": case_summaries,
    }
    _write_json(output_dir / "summary_solver.json", summary)
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run solver on pre-generated hackathon cases.")
    parser.add_argument("--input-dir", type=Path, default=Path("hackathon/artifacts"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("hackathon/artifacts_solver"),
        help="Directory where solver outputs will be written (separate from input-dir).",
    )
    parser.add_argument("--time-limit-s", type=float, default=8.0)
    parser.add_argument("--beam-width", type=int, default=2)
    parser.add_argument("--topk-items", type=int, default=4)
    parser.add_argument("--topk-moves", type=int, default=4)
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    summary = solve_batch(
        args.input_dir,
        output_dir=args.output_dir,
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

