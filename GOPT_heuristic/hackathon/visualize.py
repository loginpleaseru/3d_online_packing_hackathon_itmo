from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import cm


def _placement_boxes(response: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(response.get("placements", []))


def save_visualization(
    request: Dict[str, Any],
    response: Dict[str, Any],
    validation: Dict[str, Any],
    output_path: Path,
    *,
    title: str | None = None,
    extra_lines: List[str] | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pallet = request["pallet"]
    placements = _placement_boxes(response)
    total_items = sum(int(box["quantity"]) for box in request["boxes"])
    metrics = validation.get("metrics", {})
    unplaced = response.get("unplaced", [])

    figure = plt.figure(figsize=(16, 9))
    axis = figure.add_subplot(1, 2, 1, projection="3d")
    text_axis = figure.add_subplot(1, 2, 2)
    text_axis.axis("off")

    colors = cm.get_cmap("tab20", max(len(placements), 1))
    for index, placement in enumerate(placements):
        position = placement["position"]
        dims = placement["dimensions_placed"]
        axis.bar3d(
            position["x_mm"],
            position["y_mm"],
            position["z_mm"],
            dims["length_mm"],
            dims["width_mm"],
            dims["height_mm"],
            color=colors(index),
            shade=True,
            alpha=0.75,
            edgecolor="black",
            linewidth=0.3,
        )

    axis.set_xlim(0, pallet["length_mm"])
    axis.set_ylim(0, pallet["width_mm"])
    axis.set_zlim(0, pallet["max_height_mm"])
    axis.set_xlabel("length (mm)")
    axis.set_ylabel("width (mm)")
    axis.set_zlabel("height (mm)")
    axis.set_title(title or request["task_id"])

    validity_line = "valid" if validation.get("valid") else validation.get("error", "invalid")
    summary_lines = [
        f"task_id: {request['task_id']}",
        f"placed: {len(placements)} / {total_items}",
        f"unplaced_groups: {len(unplaced)}",
        f"validity: {validity_line}",
        f"final_score: {validation.get('final_score', 0.0):.4f}" if validation.get("valid") else "final_score: 0.0000",
        f"volume_utilization: {metrics.get('volume_utilization', 0.0):.4f}",
        f"item_coverage: {metrics.get('item_coverage', 0.0):.4f}",
        f"fragility_score: {metrics.get('fragility_score', 0.0):.4f}",
        f"time_score: {metrics.get('time_score', 0.0):.4f}",
        f"solve_time_ms: {response.get('solve_time_ms', 0)}",
    ]
    if unplaced:
        summary_lines.append("")
        summary_lines.append("unplaced:")
        for entry in unplaced[:12]:
            summary_lines.append(
                f"- {entry['sku_id']} x{entry['quantity_unplaced']} ({entry['reason']})"
            )
        if len(unplaced) > 12:
            summary_lines.append(f"... {len(unplaced) - 12} more")
    if extra_lines:
        summary_lines.append("")
        summary_lines.extend(extra_lines)

    text_axis.text(
        0.0,
        1.0,
        "\n".join(summary_lines),
        va="top",
        ha="left",
        family="monospace",
        fontsize=11,
    )

    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
