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


def _write_one_case(
    case_dir: Path,
    task_id: str,
    seed: int,
    generator_config: GeneratorConfig,
) -> None:
    """Generate and write a single case into case_dir."""
    generated = generate_case(task_id, seed=seed, config=generator_config)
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

    fig = build_figure_from_metadata(
        {
            "box_tree": ground_truth["box_tree"],
            "ground_truth_response": ground_truth["ground_truth_response"],
            "weights_by_sku": ground_truth.get("weights_by_sku"),
            "flags_by_sku": ground_truth.get("flags_by_sku"),
            "leaf_boxes": ground_truth.get("leaf_boxes"),
        },
        title=f"{task_id} | generator layout",
    )
    fig.write_html(str(case_dir / "generator_layout.html"), include_plotlyjs="cdn")


def generate_single_case(
    output_dir: Path,
    case_index: int,
    *,
    seed: int,
    generator_config: GeneratorConfig,
) -> Path:
    """Generate one case with task_id generated_case_{case_index:03d}. Returns case_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    task_id = f"generated_case_{case_index:03d}"
    case_dir = output_dir / task_id
    _write_one_case(case_dir, task_id, seed=seed + case_index, generator_config=generator_config)
    return case_dir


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

        _write_one_case(case_dir, task_id, seed=seed + offset, generator_config=generator_config)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate hackathon cases (data only, no solver).")
    parser.add_argument("--output-dir", type=Path, default=Path("hackathon/artifacts"))
    parser.add_argument("--num-cases", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-items", type=int, default=15)
    parser.add_argument("--max-items", type=int, default=25)
    parser.add_argument("--min-size-mm", type=int, default=80)
    parser.add_argument("--max-gap-mm", type=int, default=24)
    parser.add_argument(
        "--scenario",
        type=str,
        default="mixed",
        choices=[
            "many_small",
            "mostly_big",
            "mostly_tall",
            "thin_upright",
            "mixed",
            "mostly_nonstackable",
            "mostly_fragile",
            "weight_limited",
        ],
        help="Scenario controlling split strategy and box attributes.",
    )
    parser.add_argument(
        "--case-index",
        type=int,
        default=None,
        metavar="N",
        help="If set, generate only one case with task_id generated_case_N (e.g. 2 → case_002).",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    config = GeneratorConfig(
        min_items=args.min_items,
        max_items=args.max_items,
        min_size_mm=args.min_size_mm,
        max_gap_mm=args.max_gap_mm,
        scenario=args.scenario,
    )
    if args.case_index is not None:
        generate_single_case(
            args.output_dir,
            args.case_index,
            seed=args.seed,
            generator_config=config,
        )
        return
    generate_batch(
        args.output_dir,
        num_cases=args.num_cases,
        seed=args.seed,
        generator_config=config,
    )


if __name__ == "__main__":
    main()

