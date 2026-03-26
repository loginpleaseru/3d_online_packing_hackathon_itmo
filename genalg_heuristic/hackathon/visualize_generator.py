from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import plotly.graph_objects as go


def _cuboid_edges(x0: float, y0: float, z0: float, dx: float, dy: float, dz: float) -> Tuple[List[float], List[float], List[float]]:
    """Return (ex, ey, ez) for the 12 edges of an axis-aligned cuboid (for wireframe overlay)."""
    x1, y1, z1 = x0 + dx, y0 + dy, z0 + dz
    vx = [x0, x1, x1, x0, x0, x1, x1, x0]
    vy = [y0, y0, y1, y1, y0, y0, y1, y1]
    vz = [z0, z0, z0, z0, z1, z1, z1, z1]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    ex, ey, ez = [], [], []
    for a, b in edges:
        ex += [vx[a], vx[b], None]
        ey += [vy[a], vy[b], None]
        ez += [vz[a], vz[b], None]
    return ex, ey, ez


Color = str


_PALETTE: List[Color] = [
    "#4E79A7",
    "#F28E2B",
    "#E15759",
    "#76B7B2",
    "#59A14F",
    "#EDC948",
    "#B07AA1",
    "#FF9DA7",
    "#9C755F",
    "#BAB0AC",
    "#1F77B4",
    "#FF7F0E",
    "#2CA02C",
    "#D62728",
    "#9467BD",
    "#8C564B",
    "#E377C2",
    "#7F7F7F",
    "#BCBD22",
    "#17BECF",
]


def _cuboid_traces(
    x0: float,
    y0: float,
    z0: float,
    dx: float,
    dy: float,
    dz: float,
    color: str,
    name: str,
    *,
    opacity: float = 1.0,
    hover_lines: Optional[List[str]] = None,
    show_wireframe: bool = False,
) -> Tuple[go.Mesh3d, Optional[go.Scatter3d]]:
    """
    Axis-aligned cuboid, adapted from genpack.visualization.plot3d._cuboid_traces.
    Coordinate convention here matches the hackathon format:
    - x: length
    - y: width
    - z: height
    """
    x1, y1, z1 = x0 + dx, y0 + dy, z0 + dz
    vx = [x0, x1, x1, x0, x0, x1, x1, x0]
    vy = [y0, y0, y1, y1, y0, y0, y1, y1]
    vz = [z0, z0, z0, z0, z1, z1, z1, z1]

    # 12 triangles (2 per face), outward normals:
    # Bottom (-Z):  0-2-1, 0-3-2
    # Top    (+Z):  4-5-6, 4-6-7
    # Front  (-Y):  0-1-5, 0-5-4
    # Back   (+Y):  3-6-2, 3-7-6
    # Left   (-X):  0-4-7, 0-7-3
    # Right  (+X):  1-2-6, 1-6-5
    i = [0, 0, 4, 4, 0, 0, 3, 3, 0, 0, 1, 1]
    j = [2, 3, 5, 6, 1, 5, 6, 7, 4, 7, 2, 6]
    k = [1, 2, 6, 7, 5, 4, 2, 6, 7, 3, 6, 5]

    hover_text = "<br>".join(
        [
            f"<b>{name}</b>",
            f"Origin: ({x0:.0f}, {y0:.0f}, {z0:.0f})",
            f"Size: {dx:.0f} × {dy:.0f} × {dz:.0f}",
            *list(hover_lines or []),
        ]
    )

    mesh = go.Mesh3d(
        x=vx,
        y=vy,
        z=vz,
        i=i,
        j=j,
        k=k,
        color=color,
        opacity=opacity,
        name=name,
        showlegend=True,
        hovertemplate=hover_text + "<extra></extra>",
        flatshading=True,
        lighting=dict(
            ambient=0.5,
            diffuse=0.9,
            specular=0.3,
            roughness=0.6,
            fresnel=0.2,
        ),
        lightposition=dict(x=200, y=200, z=1000),
    )

    # Wireframe edges (12 edges of a box)
    ex: List[float] = []
    ey: List[float] = []
    ez: List[float] = []
    edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),  # bottom
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),  # top
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),  # verticals
    ]
    for a, b in edges:
        ex += [vx[a], vx[b], None]
        ey += [vy[a], vy[b], None]
        ez += [vz[a], vz[b], None]

    wire: Optional[go.Scatter3d] = None
    if show_wireframe:
        wire = go.Scatter3d(
            x=ex,
            y=ey,
            z=ez,
            mode="lines",
            line=dict(color="rgba(30,30,30,0.35)", width=1.0),
            showlegend=False,
            hoverinfo="skip",
        )
    return mesh, wire


def _container_traces(
    length_mm: int,
    width_mm: int,
    height_mm: int,
) -> Tuple[go.Scatter3d, go.Mesh3d]:
    """Transparent wireframe + floor for the pallet container."""
    L, W, H = length_mm, width_mm, height_mm
    ex: List[float] = []
    ey: List[float] = []
    ez: List[float] = []
    edges = [
        ((0, 0, 0), (L, 0, 0)),
        ((L, 0, 0), (L, W, 0)),
        ((L, W, 0), (0, W, 0)),
        ((0, W, 0), (0, 0, 0)),
        ((0, 0, H), (L, 0, H)),
        ((L, 0, H), (L, W, H)),
        ((L, W, H), (0, W, H)),
        ((0, W, H), (0, 0, H)),
        ((0, 0, 0), (0, 0, H)),
        ((L, 0, 0), (L, 0, H)),
        ((L, W, 0), (L, W, H)),
        ((0, W, 0), (0, W, H)),
    ]
    for (ax, ay, az), (bx, by, bz) in edges:
        ex += [ax, bx, None]
        ey += [ay, by, None]
        ez += [az, bz, None]

    wire = go.Scatter3d(
        x=ex,
        y=ey,
        z=ez,
        mode="lines",
        line=dict(color="rgba(80,80,80,0.8)", width=2),
        showlegend=False,
        hoverinfo="skip",
        name="Pallet",
    )
    floor = go.Mesh3d(
        x=[0, L, L, 0],
        y=[0, 0, W, W],
        z=[0, 0, 0, 0],
        i=[0, 0],
        j=[1, 2],
        k=[2, 3],
        color="#CCCCCC",
        opacity=0.15,
        showlegend=False,
        hoverinfo="skip",
    )
    return wire, floor


def build_figure_from_metadata(metadata: Dict[str, Any], title: str) -> go.Figure:
    pallet = metadata["box_tree"]["pallet"]
    length_mm = int(pallet["length_mm"])
    width_mm = int(pallet["width_mm"])
    height_mm = int(pallet["max_height_mm"])

    oracle = metadata["ground_truth_response"]
    placements = oracle["placements"]

    weights_by_sku: Dict[str, float] = metadata.get("weights_by_sku") or {}
    total_weight = sum(weights_by_sku.get(p["sku_id"], 0.0) for p in placements)

    # Mapping from sku_id to box flags (fragile, stackable, strict_upright)
    sku_flags: Dict[str, Dict[str, bool]] = dict(metadata.get("flags_by_sku") or {})
    if not sku_flags:
        for leaf in metadata.get("leaf_boxes", []):
            sku = leaf.get("sku_id")
            if not sku:
                continue
            flags = {k: bool(leaf[k]) for k in ("fragile", "stackable", "strict_upright") if k in leaf}
            if flags:
                sku_flags[sku] = flags

    traces: List[go.BaseTraceType] = []
    for tr in _container_traces(length_mm, width_mm, height_mm):
        traces.append(tr)

    for idx, p in enumerate(sorted(placements, key=lambda v: (v["position"]["z_mm"], v["position"]["y_mm"], v["position"]["x_mm"]))):
        pos = p["position"]
        dims = p["dimensions_placed"]
        x0 = float(pos["x_mm"])
        y0 = float(pos["y_mm"])
        z0 = float(pos["z_mm"])
        dx = float(dims["length_mm"])
        dy = float(dims["width_mm"])
        dz = float(dims["height_mm"])

        flags = sku_flags.get(p["sku_id"], {})
        fragile = bool(flags.get("fragile", False))
        stackable = bool(flags.get("stackable", True))
        weight_kg = weights_by_sku.get(p["sku_id"], 0.0)

        # Same palette for all boxes; lines (dotted/dashed) indicate non-stackable/fragile.
        color = _PALETTE[idx % len(_PALETTE)]

        label = f"{p['sku_id']} (idx={idx})"
        hover_lines = [
            f"Volume: {dx * dy * dz:.0f}",
            f"Weight: {weight_kg:.2f} kg",
            f"Pos: ({x0:.0f}, {y0:.0f}, {z0:.0f})",
        ]
        mesh, wire = _cuboid_traces(
            x0,
            y0,
            z0,
            dx,
            dy,
            dz,
            color,
            label,
            hover_lines=hover_lines,
            show_wireframe=False,
        )
        traces.append(mesh)
        if wire is not None:
            traces.append(wire)

        # Bold black dotted edges for non-stackable items.
        if not stackable:
            ex, ey, ez = _cuboid_edges(x0, y0, z0, dx, dy, dz)
            traces.append(
                go.Scatter3d(
                    x=ex,
                    y=ey,
                    z=ez,
                    mode="lines",
                    line=dict(color="black", width=4, dash="dot"),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        # Dashed bold edges for fragile items (so they are visible).
        if fragile:
            ex, ey, ez = _cuboid_edges(x0, y0, z0, dx, dy, dz)
            traces.append(
                go.Scatter3d(
                    x=ex,
                    y=ey,
                    z=ez,
                    mode="lines",
                    line=dict(color="darkred", width=3, dash="dash"),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

    stats_lines = [
        "<b>Bin stats</b>",
        f"Items: {len(placements)}",
        f"Total weight: {total_weight:.1f} kg",
    ]
    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=18, family="Arial"),
        ),
        scene=dict(
            xaxis=dict(title="X (length, mm)", range=[-20, length_mm + 20], showgrid=True),
            yaxis=dict(title="Y (width, mm)", range=[-20, width_mm + 20], showgrid=True),
            zaxis=dict(title="Z (height, mm)", range=[-10, height_mm + 20], showgrid=True),
            aspectmode="data",
            bgcolor="rgba(245,248,255,1)",
            camera=dict(eye=dict(x=1.6, y=-1.6, z=1.3)),
        ),
        margin=dict(l=0, r=0, b=0, t=60),
        paper_bgcolor="#F7F9FC",
        legend=dict(
            title=dict(text="Boxes"),
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#CCC",
            borderwidth=1,
            itemsizing="constant",
        ),
        annotations=[
            dict(
                text="<br>".join(stats_lines),
                showarrow=False,
                xref="paper",
                yref="paper",
                x=0.99,
                y=0.99,
                xanchor="right",
                align="left",
                bgcolor="rgba(255,255,255,0.88)",
                bordercolor="#AAA",
                borderwidth=1,
                font=dict(size=10, family="monospace"),
            )
        ],
    )
    return fig


def visualize_generator_metadata(
    metadata_path: Path,
    output_html: Path,
    *,
    title: Optional[str] = None,
) -> None:
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    task_id = metadata.get("ground_truth_response", {}).get("task_id", "generated_case")
    fig = build_figure_from_metadata(metadata, title or f"{task_id} | generator layout")
    output_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_html), include_plotlyjs="cdn")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize generator oracle layout using Plotly.")
    parser.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help="Path to generator_metadata.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=False,
        help="Output HTML path (default: alongside metadata, name 'generator_layout.html')",
    )
    parser.add_argument(
        "--title",
        type=str,
        required=False,
        help="Optional custom title for the figure",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    output = args.output
    if output is None:
        output = args.metadata.with_name("generator_layout.html")
    visualize_generator_metadata(args.metadata, output, title=args.title)


if __name__ == "__main__":
    main()

