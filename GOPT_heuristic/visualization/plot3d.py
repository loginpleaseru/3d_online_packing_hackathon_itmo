"""
Interactive Plotly 3D visualization of packing solution.
Saves as HTML (interactive) and optionally PNG (static via kaleido).

Fix v2: Correct cuboid mesh face indices, proper winding order, better lighting.
"""
from __future__ import annotations
import os
import logging
from typing import List, Dict, Optional, Any, Tuple, Set

import plotly.graph_objects as go

logger = logging.getLogger(__name__)

# Distinct color palette (20 colors, cycles if more items)
_PALETTE = [
    "#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F",
    "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC",
    "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
    "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF",
]


def _cuboid_traces(
    x0,
    y0,
    z0,
    dx,
    dy,
    dz,
    color: str,
    name: str,
    opacity: float = 1.0,
    hover_lines: Optional[List[str]] = None,
    show_wireframe: bool = False,
):
    """
    Return (mesh_trace, wire_trace) for an axis-aligned cuboid.

    Vertex layout:
        0 = (x0,    y0,    z0)   bottom-front-left
        1 = (x0+dx, y0,    z0)   bottom-front-right
        2 = (x0+dx, y0+dy, z0)   bottom-back-right
        3 = (x0,    y0+dy, z0)   bottom-back-left
        4 = (x0,    y0,    z0+dz) top-front-left
        5 = (x0+dx, y0,    z0+dz) top-front-right
        6 = (x0+dx, y0+dy, z0+dz) top-back-right
        7 = (x0,    y0+dy, z0+dz) top-back-left

    6 faces × 2 triangles = 12 triangles total.
    Winding order gives outward-facing normals on all faces.
    """
    x1, y1, z1 = x0 + dx, y0 + dy, z0 + dz
    vx = [x0, x1, x1, x0,  x0, x1, x1, x0]
    vy = [y0, y0, y1, y1,  y0, y0, y1, y1]
    vz = [z0, z0, z0, z0,  z1, z1, z1, z1]

    # 12 triangles (2 per face), outward normals:
    # Bottom (-Z):  0-2-1, 0-3-2
    # Top    (+Z):  4-5-6, 4-6-7
    # Front  (-Y):  0-1-5, 0-5-4
    # Back   (+Y):  3-6-2, 3-7-6   (note: was 2-3-7, 2-7-6 → flipped for outward)
    # Left   (-X):  0-4-7, 0-7-3
    # Right  (+X):  1-2-6, 1-6-5
    i = [0, 0,   4, 4,   0, 0,   3, 3,   0, 0,   1, 1]
    j = [2, 3,   5, 6,   1, 5,   6, 7,   4, 7,   2, 6]
    k = [1, 2,   6, 7,   5, 4,   2, 6,   7, 3,   6, 5]

    hover_text = "<br>".join(
        [
            f"<b>{name}</b>",
            f"Origin: ({x0:.0f}, {y0:.0f}, {z0:.0f})",
            f"Size: {dx:.0f} × {dy:.0f} × {dz:.0f}",
            *list(hover_lines or []),
        ]
    )

    mesh = go.Mesh3d(
        x=vx, y=vy, z=vz,
        i=i, j=j, k=k,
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
    ex, ey, ez = [], [], []
    edges = [
        (0,1),(1,2),(2,3),(3,0),   # bottom ring
        (4,5),(5,6),(6,7),(7,4),   # top ring
        (0,4),(1,5),(2,6),(3,7),   # verticals
    ]
    for a, b in edges:
        ex += [vx[a], vx[b], None]
        ey += [vy[a], vy[b], None]
        ez += [vz[a], vz[b], None]

    wire = None
    if show_wireframe:
        wire = go.Scatter3d(
            x=ex, y=ey, z=ez,
            mode="lines",
            line=dict(color="rgba(30,30,30,0.35)", width=1.0),
            showlegend=False,
            hoverinfo="skip",
        )
    return mesh, wire


def _container_traces(container: Any):
    """Draw a transparent wireframe box for the container."""
    W = float(getattr(container, "width", 0.0))
    H = float(getattr(container, "height", 0.0))
    D = float(getattr(container, "depth", 0.0))
    ex, ey, ez = [], [], []
    edges = [
        ((0,0,0),(W,0,0)), ((W,0,0),(W,H,0)), ((W,H,0),(0,H,0)), ((0,H,0),(0,0,0)),
        ((0,0,D),(W,0,D)), ((W,0,D),(W,H,D)), ((W,H,D),(0,H,D)), ((0,H,D),(0,0,D)),
        ((0,0,0),(0,0,D)), ((W,0,0),(W,0,D)), ((W,H,0),(W,H,D)), ((0,H,0),(0,H,D)),
    ]
    for (ax,ay,az),(bx,by,bz) in edges:
        ex += [ax, bx, None]
        ey += [ay, by, None]
        ez += [az, bz, None]

    wire = go.Scatter3d(
        x=ex, y=ey, z=ez,
        mode="lines",
        line=dict(color="rgba(80,80,80,0.8)", width=2),
        showlegend=False,
        hoverinfo="skip",
        name="Container",
    )
    # Semi-transparent floor
    floor = go.Mesh3d(
        x=[0, W, W, 0], y=[0, 0, H, H], z=[0, 0, 0, 0],
        i=[0, 0], j=[1, 2], k=[2, 3],
        color="#CCCCCC",
        opacity=0.2,
        showlegend=False,
        hoverinfo="skip",
    )
    return wire, floor


def _container_volume(container: Any) -> float:
    vol_method = getattr(container, "volume", None)
    if callable(vol_method):
        try:
            return float(vol_method())
        except Exception:
            pass
    return float(
        getattr(container, "width", 0.0)
        * getattr(container, "height", 0.0)
        * getattr(container, "depth", 0.0)
    )


def _placement_volume(p: Any) -> float:
    vol_method = getattr(p, "volume", None)
    if callable(vol_method):
        try:
            return float(vol_method())
        except Exception:
            pass
    return float(getattr(p, "w", 0.0) * getattr(p, "h", 0.0) * getattr(p, "d", 0.0))


def _placement_weight(p: Any) -> float:
    return float(getattr(p, "weight", 0.0))


def _support_ratio(p: Any, placements: List[Any], tol: float = 1e-6) -> float:
    z = float(getattr(p, "z", 0.0))
    w = float(getattr(p, "w", 0.0))
    h = float(getattr(p, "h", 0.0))
    if z <= tol:
        return 1.0
    base_area = w * h
    if base_area <= tol:
        return 1.0
    supported = 0.0
    px = float(getattr(p, "x", 0.0))
    py = float(getattr(p, "y", 0.0))
    for o in placements:
        if o is p:
            continue
        oz = float(getattr(o, "z", 0.0))
        od = float(getattr(o, "d", 0.0))
        if abs(oz + od - z) >= tol:
            continue
        ox = float(getattr(o, "x", 0.0))
        oy = float(getattr(o, "y", 0.0))
        ow = float(getattr(o, "w", 0.0))
        oh = float(getattr(o, "h", 0.0))
        ix = max(0.0, min(px + w, ox + ow) - max(px, ox))
        iy = max(0.0, min(py + h, oy + oh) - max(py, oy))
        supported += ix * iy
    return supported / base_area if base_area > tol else 1.0


def build_figure(
    container: Any,
    placements: List[Any],
    kpi_scores: Optional[Dict[str, float]] = None,
    title: str = "GOPT 3D Bin Packing Solution",
    color_map: Optional[Dict[int, str]] = None,
    item_labels: Optional[Dict[int, str]] = None,
    legend_lines: Optional[List[str]] = None,
    summary: Optional[Dict[str, object]] = None,
    diagnostics: Optional[Dict[str, float]] = None,
    search: Optional[Dict[str, object]] = None,
    ga_report: Optional[Dict[str, object]] = None,
    validation_report: Optional[Dict[str, object]] = None,
    show_item_wireframes: bool = False,
    non_stackable_ids: Optional[Set[int]] = None,
    fragile_ids: Optional[Set[int]] = None,
    placement_orders: Optional[Dict[int, int]] = None,
) -> go.Figure:
    """Build and return a Plotly Figure. Does not save."""
    traces = list(_container_traces(container))

    for p in sorted(
        placements,
        key=lambda placement: (
            float(getattr(placement, "z", 0.0)),
            float(getattr(placement, "z", 0.0)) + float(getattr(placement, "d", 0.0)),
            int(getattr(placement, "item_id", 0)),
        ),
    ):
        item_id = int(getattr(p, "item_id", 0))
        color = (color_map or {}).get(item_id) or _PALETTE[item_id % len(_PALETTE)]
        label = (item_labels or {}).get(item_id, f"Item {item_id} | rot={getattr(p, 'rotation', 0)}")
        support_ratio = _support_ratio(p, placements)
        placement_order = (placement_orders or {}).get(item_id)
        mesh, wire = _cuboid_traces(
            float(getattr(p, "x", 0.0)),
            float(getattr(p, "y", 0.0)),
            float(getattr(p, "z", 0.0)),
            float(getattr(p, "w", 0.0)),
            float(getattr(p, "h", 0.0)),
            float(getattr(p, "d", 0.0)),
            color,
            label,
            hover_lines=[
                f"Placement order: {placement_order}" if placement_order is not None else "Placement order: n/a",
                f"Volume: {_placement_volume(p):.0f}",
                f"Weight: {_placement_weight(p):.2f}",
                f"Support: {support_ratio:.3f}",
            ],
            show_wireframe=show_item_wireframes,
        )
        traces.append(mesh)
        if wire is not None:
            traces.append(wire)

        # Rebuild edge coordinates for overlays (non-stackable / fragile).
        x0 = float(getattr(p, "x", 0.0))
        y0 = float(getattr(p, "y", 0.0))
        z0 = float(getattr(p, "z", 0.0))
        dx = float(getattr(p, "w", 0.0))
        dy = float(getattr(p, "h", 0.0))
        dz = float(getattr(p, "d", 0.0))
        x1, y1, z1 = x0 + dx, y0 + dy, z0 + dz
        vx = [x0, x1, x1, x0, x0, x1, x1, x0]
        vy = [y0, y0, y1, y1, y0, y0, y1, y1]
        vz = [z0, z0, z0, z0, z1, z1, z1, z1]
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),   # bottom
            (4, 5), (5, 6), (6, 7), (7, 4),   # top
            (0, 4), (1, 5), (2, 6), (3, 7),   # verticals
        ]

        # Extra bold black dotted edges for non-stackable items (if ids provided).
        if non_stackable_ids and item_id in non_stackable_ids:
            ex, ey, ez = [], [], []
            for a, b in edges:
                ex += [vx[a], vx[b], None]
                ey += [vy[a], vy[b], None]
                ez += [vz[a], vz[b], None]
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

        # Dashed dark-red edges for fragile items (if ids provided).
        if fragile_ids and item_id in fragile_ids:
            ex, ey, ez = [], [], []
            for a, b in edges:
                ex += [vx[a], vx[b], None]
                ey += [vy[a], vy[b], None]
                ez += [vz[a], vz[b], None]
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

    # Score annotation
    kpi_text = ""
    if kpi_scores:
        lines = ["<b>Score Metrics</b>"] + [
            f"  {k.upper()}: {v:.3f}" for k, v in kpi_scores.items()
        ]
        kpi_text = "<br>".join(lines)

    packed_vol = sum(_placement_volume(p) for p in placements)
    packed_weight = sum(_placement_weight(p) for p in placements)
    container_vol = _container_volume(container)
    max_w = float(getattr(container, "max_weight", float("inf")))
    util_pct = 100 * packed_vol / container_vol if container_vol > 0 else 0.0
    weight_pct = (
        100 * packed_weight / max_w
        if max_w not in (0.0, float("inf")) and max_w > 0
        else 0.0
    )
    stats_lines = [
        "<b>Bin Stats</b>",
        f"Packed items: {len(placements)}",
        f"Volume util: {util_pct:.1f}%",
        f"Weight util: {weight_pct:.1f}%",
        f"Total weight: {packed_weight:.1f} kg",
    ]
    if legend_lines:
        stats_lines.extend(legend_lines)
    if summary:
        unpacked = summary.get("unpacked", [])
        if isinstance(unpacked, list):
            stats_lines.append(f"Unpacked: {len(unpacked)}")
        runtime_s = summary.get("runtime_s")
        if runtime_s is not None:
            stats_lines.append(f"Runtime: {runtime_s}")
    if diagnostics:
        stats_lines.extend(
            [
                f"Height density: {diagnostics.get('height_density', 0.0):.3f}",
                f"Used height: {diagnostics.get('used_height', 0.0):.1f}",
                f"Min support: {diagnostics.get('min_support_ratio', 0.0):.3f}",
                f"Avg support: {diagnostics.get('avg_support_ratio', 0.0):.3f}",
                f"Cavities: {int(diagnostics.get('cavity_count', 0.0))}",
            ]
        )
    if validation_report:
        stats_lines.extend(
            [
                f"Validator removed: {validation_report.get('n_removed', 0)}",
                f"Support removals: {len(validation_report.get('insufficient_support', []))}",
                f"Overlap removals: {len(validation_report.get('overlaps', []))}",
            ]
        )
    if search:
        if search.get("bin_heuristic"):
            stats_lines.append(f"Heuristic: {search.get('bin_heuristic')}/{search.get('bin_policy')}")
        notes = search.get("notes")
        if isinstance(notes, list) and notes:
            stats_lines.append(f"Search note: {notes[-1]}")
    if ga_report:
        stats_lines.append(f"GA used: {ga_report.get('used', False)}")
        if ga_report.get("used"):
            stats_lines.append(f"GA pool: {ga_report.get('ga_pool_size', 0)}")
            history = ga_report.get("history", {})
            if isinstance(history, dict) and history:
                stats_lines.append(
                    f"GA best: {history.get('best_fitness_initial', 0.0):.4f} -> {history.get('best_fitness_final', 0.0):.4f}"
                )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(
            text=(
                f"{title}<br>"
                f"<sup>{len(placements)} items packed | "
                f"Volume utilization: {util_pct:.1f}%</sup>"
            ),
            font=dict(size=18, family="Arial"),
        ),
        scene=dict(
            xaxis=dict(title="X (mm)", range=[-20, float(getattr(container, "width", 0.0)) + 20], showgrid=True),
            yaxis=dict(title="Y (mm)", range=[-20, float(getattr(container, "height", 0.0)) + 20], showgrid=True),
            zaxis=dict(title="Z (mm)", range=[-10, float(getattr(container, "depth", 0.0)) + 20], showgrid=True),
            aspectmode="data",
            bgcolor="rgba(245,248,255,1)",
            camera=dict(eye=dict(x=1.6, y=-1.6, z=1.3)),
        ),
        margin=dict(l=0, r=0, b=0, t=90),
        paper_bgcolor="#F7F9FC",
        legend=dict(
            title=dict(text="Items"),
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#CCC",
            borderwidth=1,
            itemsizing="constant",
        ),
        annotations=(
            [
                dict(
                    text=kpi_text,
                    showarrow=False,
                    xref="paper", yref="paper",
                    x=0.01, y=0.99,
                    align="left",
                    bgcolor="rgba(255,255,255,0.85)",
                    bordercolor="#AAA",
                    borderwidth=1,
                    font=dict(size=10, family="monospace"),
                )
            ] if kpi_text else []
        ) + [
            dict(
                text="<br>".join(stats_lines),
                showarrow=False,
                xref="paper", yref="paper",
                x=0.99, y=0.99,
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


def visualize(
    container: Any,
    placements: List[Any],
    kpi_scores: Optional[Dict[str, float]] = None,
    output_path: str = "output/visualization.html",
    title: str = "GOPT 3D Bin Packing Solution",
    save_png: bool = True,
    color_map: Optional[Dict[int, str]] = None,
    item_labels: Optional[Dict[int, str]] = None,
    legend_lines: Optional[List[str]] = None,
    summary: Optional[Dict[str, object]] = None,
    diagnostics: Optional[Dict[str, float]] = None,
    search: Optional[Dict[str, object]] = None,
    ga_report: Optional[Dict[str, object]] = None,
    validation_report: Optional[Dict[str, object]] = None,
    show_item_wireframes: bool = False,
    non_stackable_ids: Optional[Set[int]] = None,
    fragile_ids: Optional[Set[int]] = None,
    placement_orders: Optional[Dict[int, int]] = None,
) -> str:
    """
    Create and save interactive Plotly 3D visualization.
    Returns the path to the saved HTML file.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig = build_figure(
        container,
        placements,
        kpi_scores,
        title,
        color_map,
        item_labels,
        legend_lines,
        summary=summary,
        diagnostics=diagnostics,
        search=search,
        ga_report=ga_report,
        validation_report=validation_report,
        show_item_wireframes=show_item_wireframes,
        non_stackable_ids=non_stackable_ids,
        fragile_ids=fragile_ids,
        placement_orders=placement_orders,
    )

    # Save HTML
    fig.write_html(output_path, include_plotlyjs="cdn")
    logger.info(f"Visualization saved: {output_path}")

    # Save PNG
    if save_png:
        png_path = output_path.replace(".html", ".png")
        try:
            fig.write_image(png_path, width=1400, height=900)
            logger.info(f"PNG saved: {png_path}")
        except Exception as e:
            logger.warning(f"PNG export failed (kaleido may not be installed): {e}")

    return output_path


def visualize_side_by_side(
    container: Any,
    placements_before: List[Any],
    placements_after: List[Any],
    output_path: str = "output/comparison.html",
    title_before: str = "Before",
    title_after: str = "After",
) -> str:
    """Save a two-panel HTML comparing two packing states."""
    from plotly.subplots import make_subplots

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=[title_before, title_after],
    )

    def _add_traces(pls, col):
        for tr in _container_traces(container):
            fig.add_trace(tr, row=1, col=col)
        for p in pls:
            color = _PALETTE[p.item_id % len(_PALETTE)]
            mesh, wire = _cuboid_traces(p.x, p.y, p.z, p.w, p.h, p.d, color, f"Item {p.item_id}")
            fig.add_trace(mesh, row=1, col=col)
            if wire is not None:
                fig.add_trace(wire, row=1, col=col)

    _add_traces(placements_before, 1)
    _add_traces(placements_after, 2)

    scene_common = dict(
        aspectmode="data",
        xaxis=dict(range=[-10, float(getattr(container, 'width', 0.0)) + 10]),
        yaxis=dict(range=[-10, float(getattr(container, 'height', 0.0)) + 10]),
        zaxis=dict(range=[-10, float(getattr(container, 'depth', 0.0)) + 10]),
        camera=dict(eye=dict(x=1.6, y=-1.6, z=1.3)),
    )
    fig.update_layout(
        scene=scene_common,
        scene2=scene_common,
        margin=dict(l=0, r=0, b=0, t=60),
        paper_bgcolor="#F7F9FC",
        showlegend=False,
    )

    fig.write_html(output_path, include_plotlyjs="cdn")
    logger.info(f"Side-by-side viz saved: {output_path}")
    return output_path


def visualize_multi(
    container_placements: List[Tuple[Any, List[Any]]],
    output_path: str = "output/visualization_multi.html",
    title: str = "GOPT Multi-Bin Solution",
) -> str:
    """Save a multi-panel HTML visualizing all containers."""
    from plotly.subplots import make_subplots
    import math

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    n_bins = len(container_placements)
    cols = min(3, n_bins)
    rows = math.ceil(n_bins / cols)

    subplot_titles = [f"Bin {i+1} (vol: {sum(p.volume() for p in pls)/c.volume()*100:.1f}%, wt: {sum(p.weight for p in pls)/c.max_weight*100:.1f}%)"
                      for i, (c, pls) in enumerate(container_placements)]

    fig = make_subplots(
        rows=rows, cols=cols,
        specs=[[{"type": "scene"} for _ in range(cols)] for _ in range(rows)],
        subplot_titles=subplot_titles,
        vertical_spacing=0.05,
        horizontal_spacing=0.05,
    )

    for i, (c, pls) in enumerate(container_placements):
        r = (i // cols) + 1
        col = (i % cols) + 1

        for tr in _container_traces(c):
            fig.add_trace(tr, row=r, col=col)
        
        for p in pls:
            color = _PALETTE[p.item_id % len(_PALETTE)]
            mesh, wire = _cuboid_traces(p.x, p.y, p.z, p.w, p.h, p.d, color, f"Item {p.item_id}")
            fig.add_trace(mesh, row=r, col=col)
            if wire is not None:
                fig.add_trace(wire, row=r, col=col)

        # Update scene
        fig.update_layout(**{
            f"scene{i+1}": dict(
                aspectmode="data",
                xaxis=dict(range=[-10, c.width + 10]),
                yaxis=dict(range=[-10, c.height + 10]),
                zaxis=dict(range=[-10, c.depth + 10]),
                camera=dict(eye=dict(x=1.6, y=-1.6, z=1.3)),
            )
        })

    fig.update_layout(
        title=dict(text=f"{title} ({n_bins} Bins)"),
        margin=dict(l=0, r=0, b=0, t=60),
        paper_bgcolor="#F7F9FC",
        showlegend=False,
        height=400 * rows,
    )

    fig.write_html(output_path, include_plotlyjs="cdn")
    logger.info(f"Multi-bin viz saved: {output_path}")
    return output_path

def visualize_multi_side_by_side(
    container_placements: List[Tuple[Container, List[Placement]]],
    output_path: str = "output/visualization_multi_sbs.html",
    title: str = "GOPT Side-by-Side Multi-Bin Solution",
    spacing_factor: float = 1.2,
) -> str:
    """
    Render all containers in a SINGLE 3D scene, offset by their width.
    This allows rotating all pallets together.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    
    all_traces = []
    current_x_offset = 0.0
    
    for i, (c, pls) in enumerate(container_placements):
        # Container wireframe with offset
        W, H, D = c.width, c.height, c.depth
        ex, ey, ez = [], [], []
        edges = [
            ((0,0,0),(W,0,0)), ((W,0,0),(W,H,0)), ((W,H,0),(0,H,0)), ((0,H,0),(0,0,0)),
            ((0,0,D),(W,0,D)), ((W,0,D),(W,H,D)), ((W,H,D),(0,H,D)), ((0,H,D),(0,0,D)),
            ((0,0,0),(0,0,D)), ((W,0,0),(W,0,D)), ((W,H,0),(W,H,D)), ((0,H,0),(0,H,D)),
        ]
        for (ax,ay,az),(bx,by,bz) in edges:
            ex += [ax + current_x_offset, bx + current_x_offset, None]
            ey += [ay, by, None]
            ez += [az, bz, None]

        all_traces.append(go.Scatter3d(
            x=ex, y=ey, z=ez,
            mode="lines",
            line=dict(color="rgba(100,100,100,0.5)", width=2),
            showlegend=False,
            hoverinfo="skip",
            name=f"Bin {i}"
        ))

        # Items with offset
        for p in pls:
            color = _PALETTE[p.item_id % len(_PALETTE)]
            label = f"Bin {i} | Item {p.item_id}"
            mesh, wire = _cuboid_traces(p.x + current_x_offset, p.y, p.z, p.w, p.h, p.d, color, label)
            all_traces.append(mesh)
            if wire is not None:
                all_traces.append(wire)

        total_vol = sum(p.volume() for p in pls)
        total_weight = sum(p.weight for p in pls)
        all_traces.append(go.Scatter3d(
            x=[current_x_offset + W / 2.0],
            y=[H / 2.0],
            z=[D + 20],
            mode="text",
            text=[f"Bin {i}<br>vol {100 * total_vol / c.volume():.1f}%<br>wt {100 * total_weight / c.max_weight:.1f}%"],
            showlegend=False,
            hoverinfo="skip",
        ))
        
        current_x_offset += c.width * spacing_factor

    fig = go.Figure(data=all_traces)
    fig.update_layout(
        title=dict(text=f"{title} ({len(container_placements)} Bins)"),
        scene=dict(
            aspectmode="data",
            xaxis=dict(title="X (mm)"),
            yaxis=dict(title="Y (mm)"),
            zaxis=dict(title="Z (mm)"),
            camera=dict(eye=dict(x=1.8, y=-1.8, z=1.5)),
        ),
        margin=dict(l=0, r=0, b=0, t=60),
        paper_bgcolor="#F7F9FC",
        showlegend=False,
    )

    fig.write_html(output_path, include_plotlyjs="cdn")
    logger.info(f"Multi-bin SBS viz saved: {output_path}")
    return output_path
