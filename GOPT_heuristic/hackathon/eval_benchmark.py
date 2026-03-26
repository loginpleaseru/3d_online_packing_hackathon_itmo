from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

from hackathon.placement_order import add_placement_order
from hackathon.solve import solve as solve_hackathon, _save_visualization as save_plotly_visualization
from hackathon.validator import evaluate_solution
from hackathon.visualize import save_visualization


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def _evaluate_case(request_path: Path, out_dir: Path, fast: bool) -> Tuple[float, Dict[str, Any]]:
    request = _read_json(request_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Run solver inference (single-bin) on this request.
    response, placements, container, item_meta = solve_hackathon(
        request,
        output_dir=str(out_dir / "pipeline"),
        fast=fast,
    )
    _write_json(out_dir / "prediction_response.json", response)
    _write_json(
        out_dir / "prediction_response_with_order.json",
        add_placement_order(response),
    )

    # Validator is the single source of truth for the score.
    validation = evaluate_solution(request, response)
    _write_json(out_dir / "prediction_validation.json", validation)

    # Save a PNG visualization with all score-driving metrics (matplotlib).
    save_visualization(
        request=request,
        response=response,
        validation=validation,
        output_path=out_dir / "prediction_visualization.png",
        title=f"{request.get('task_id', request_path.stem)} | prediction",
        extra_lines=[],
    )

    # Save an interactive 3D Plotly visualization as HTML (plus PNG) using the
    # same helper as the main solver CLI.
    task_id = request.get("task_id", request_path.stem)
    html_base = out_dir / f"viz_plotly_{task_id}.html"
    save_plotly_visualization(
        container=container,
        placements=placements,
        output_path=str(html_base),
        task_id=task_id,
        item_meta=item_meta,
        score_info=validation,
    )

    final_score = float(validation.get("final_score", 0.0)) if validation.get("valid") else 0.0
    return final_score, validation


def eval_benchmark(root_dir: Path, results_root: Path, fast: bool) -> None:
    """
    Run the hackathon solver on all request.json files under root_dir and
    save prediction JSONs, validator outputs, and PNG visualizations.
    """
    request_files = sorted(root_dir.glob("**/request.json"))
    best_score = -1.0
    best_case: str | None = None

    for request_path in request_files:
        case_dir = request_path.parent
        task_id = case_dir.name
        out_dir = results_root / task_id

        score, validation = _evaluate_case(request_path, out_dir, fast=fast)
        print(
            f"{task_id}: valid={validation.get('valid', False)} "
            f"score={score:.4f}"
        )

        if score > best_score:
            best_score = score
            best_case = task_id

    if best_case is not None:
        print("\nBest case by validator score:")
        print(f"  task_id: {best_case}")
        print(f"  score  : {best_score:.4f}")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run solver inference and validator scoring on a benchmark of generated hackathon cases."
    )
    parser.add_argument(
        "--root-dir",
        type=Path,
        default=Path("hackathon/generated_benchmark"),
        help="Root directory containing per-case folders with request.json files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("hackathon/eval_results"),
        help="Root directory where solver outputs and visualizations will be saved.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        default=False,
        help="Use the solver's fast mode (lower quality but quicker).",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    eval_benchmark(args.root_dir, args.output_dir, fast=args.fast)


if __name__ == "__main__":
    main()

