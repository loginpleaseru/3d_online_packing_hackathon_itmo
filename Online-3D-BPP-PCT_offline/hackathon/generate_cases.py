from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from hackathon.generator import GeneratorConfig, generate_case, strip_generator_metadata
from hackathon.validator import evaluate_solution
from hackathon.visualize import save_visualization
from hackathon.visualize_generator import build_figure_from_metadata


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def generate_batch(
    output_dir: Path,
    *,
    num_cases: int,
    seed: int,
    generator_config: GeneratorConfig,
) -> None:
    """
    Generate synthetic requests and oracle layouts only.

    This does NOT run the solver – it only:
    - calls the generator,
    - saves request.json, generator_metadata.json, ground_truth_response.json,
    - validates the oracle once,
    - saves ground_truth_visualization.png (matplotlib),
    - and saves generator_layout.html (Plotly, like genpack.plot3d).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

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

        # Also save interactive Plotly visualization of the oracle layout,
        # following the style from genpack/visualization/plot3d.py.
        fig = build_figure_from_metadata(
            {
                "box_tree": ground_truth["box_tree"],
                "ground_truth_response": ground_truth["ground_truth_response"],
            },
            title=f"{task_id} | generator layout",
        )
        fig.write_html(str(case_dir / "generator_layout.html"), include_plotlyjs="cdn")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate hackathon cases (data only, no solver).")
    parser.add_argument("--output-dir", type=Path, default=Path("hackathon/artifacts"))
    parser.add_argument("--num-cases", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-items", type=int, default=15)
    parser.add_argument("--max-items", type=int, default=25)
    parser.add_argument("--min-size-mm", type=int, default=80)
    parser.add_argument("--max-gap-mm", type=int, default=24)
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    generate_batch(
        args.output_dir,
        num_cases=args.num_cases,
        seed=args.seed,
        generator_config=GeneratorConfig(
            min_items=args.min_items,
            max_items=args.max_items,
            min_size_mm=args.min_size_mm,
            max_gap_mm=args.max_gap_mm,
        ),
    )


if __name__ == "__main__":
    main()

