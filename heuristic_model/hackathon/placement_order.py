from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List


def _placement_sort_key(placement: Dict[str, Any]) -> tuple:
    position = placement.get("position", {})
    return (
        int(position.get("z_mm", 0)),
        int(position.get("x_mm", 0)),
        int(position.get("y_mm", 0)),
        str(placement.get("sku_id", "")),
        int(placement.get("instance_index", 0)),
    )


def add_placement_order(
    response: Dict[str, Any],
    order_field: str = "placement_order",
) -> Dict[str, Any]:
    """
    Return a copy of the solver response with per-placement stacking order.

    Ordering rule:
    - lower `z_mm` first;
    - for ties, sort deterministically by `x_mm`, `y_mm`, `sku_id`,
      `instance_index`.
    """
    ordered_response = copy.deepcopy(response)
    placements: List[Dict[str, Any]] = ordered_response.get("placements", [])

    ranked_indices = sorted(
        range(len(placements)),
        key=lambda index: _placement_sort_key(placements[index]),
    )

    for order, index in enumerate(ranked_indices, start=1):
        placements[index][order_field] = order

    return ordered_response


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Annotate hackathon prediction_response.json with per-SKU placement order."
        )
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        required=True,
        help="Path to prediction_response.json.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output JSON path. Defaults to <input_stem>_with_order.json.",
    )
    parser.add_argument(
        "--field-name",
        default="placement_order",
        help="Name of the field added to each item in placements.",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    response = _read_json(args.input)
    enriched = add_placement_order(response, order_field=args.field_name)

    output_path = args.output
    if output_path is None:
        output_path = args.input.with_name(f"{args.input.stem}_with_order.json")

    _write_json(output_path, enriched)


if __name__ == "__main__":
    main()
