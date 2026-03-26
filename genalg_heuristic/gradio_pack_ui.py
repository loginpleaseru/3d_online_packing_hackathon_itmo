#!/usr/bin/env python3
"""
Single-file Gradio UI for GENPACK 3D bin packing.

- Choose a predefined pallet or enter custom bin size.
- Add one or more box types (L×W×H mm, quantity, strict upright, fragile, stackable).
- Each added box set appears as its own block; use "Remove" on a block to delete it.
- Click Pack to run the solver and show an interactive Plotly 3D view.
- Click Clear to reset and start over.

Run from project root:
  pip install gradio>=4.0.0
  python gradio_pack_ui.py

Then open http://localhost:7860 in your browser.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MAX_BOX_SET_BLOCKS = 20  # Max number of box set blocks shown (each deletable)

# Project root on path
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Reduce solver log noise
logging.getLogger("genpack").setLevel(logging.WARNING)
logging.getLogger("hackathon").setLevel(logging.WARNING)
logging.getLogger("ga").setLevel(logging.WARNING)

# Predefined pallets (same as generator_orig / generate_uniform_scenarios)
PALLETS = {
    "EUR 1200×800": {
        "type_id": "EUR_1200x800",
        "length_mm": 1200,
        "width_mm": 800,
        "max_height_mm": 1800,
        "max_weight_kg": 1000.0,
    },
    "EUR 1200×1000": {
        "type_id": "EUR_1200x1000",
        "length_mm": 1200,
        "width_mm": 1000,
        "max_height_mm": 2000,
        "max_weight_kg": 1000.0,
    },
    "US 48×40 in": {
        "type_id": "US_48x40",
        "length_mm": 1219,
        "width_mm": 1016,
        "max_height_mm": 2000,
        "max_weight_kg": 1000.0,
    },
}

# Human-readable reason for unplaced items
UNPLACED_REASON_LABELS = {
    "weight_limit_exceeded": "Weight limit exceeded (bin max weight)",
    "height_limit_exceeded": "Box too large for bin dimensions",
    "no_space": "No space in layout (solver could not place)",
}


def get_pallet_from_ui(
    preset: str,
    custom_length: Optional[float],
    custom_width: Optional[float],
    custom_height: Optional[float],
    custom_weight: Optional[float],
) -> Dict[str, Any]:
    if preset == "Custom":
        length = custom_length if custom_length is not None and custom_length > 0 else 1200
        width = custom_width if custom_width is not None and custom_width > 0 else 800
        height = custom_height if custom_height is not None and custom_height > 0 else 1800
        return {
            "type_id": "custom",
            "length_mm": int(length),
            "width_mm": int(width),
            "max_height_mm": int(height),
            "max_weight_kg": float(custom_weight if custom_weight is not None and custom_weight > 0 else 1000.0),
        }
    return dict(PALLETS.get(preset, PALLETS["EUR 1200×800"]))


def box_set_to_request_box(index: int, d: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "sku_id": f"SKU-{index + 1}",
        "description": f"Box set {index + 1}",
        "length_mm": int(d["length_mm"]),
        "width_mm": int(d["width_mm"]),
        "height_mm": int(d["height_mm"]),
        "weight_kg": float(d.get("weight_kg", 10.0)),
        "quantity": int(d["quantity"]),
        "strict_upright": bool(d["strict_upright"]),
        "fragile": bool(d["fragile"]),
        "stackable": bool(d["stackable"]),
    }


def build_request(
    pallet: Dict[str, Any],
    box_sets: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "task_id": "gradio_pack",
        "pallet": pallet,
        "boxes": [box_set_to_request_box(i, b) for i, b in enumerate(box_sets)],
    }


def run_pack_and_plot(
    preset: str,
    custom_length: Optional[float],
    custom_width: Optional[float],
    custom_height: Optional[float],
    custom_weight: Optional[float],
    box_sets: List[Dict[str, Any]],
    fast: bool,
) -> Tuple[Any, str]:
    if not box_sets:
        return None, "Add at least one box set (fill the form and click ➕ Add box set), then click Pack."
    pallet = get_pallet_from_ui(
        preset, custom_length, custom_width, custom_height, custom_weight
    )
    request = build_request(pallet, box_sets)
    try:
        from hackathon.solve import solve
        from visualization.plot3d import build_figure

        with tempfile.TemporaryDirectory() as tmp:
            response, placements, container, item_meta = solve(
                request,
                output_dir=tmp,
                fast=fast,
            )
        if not placements:
            return None, "Solver produced no placements. Try fewer or smaller boxes."
        # Build status: placed count, weight, and why some were not placed
        total_requested = sum(b["quantity"] for b in request["boxes"])
        n_placed = len(placements)
        total_weight_placed = sum(
            item_meta.get(p.item_id, {}).get("orig_box", {}).get("weight_kg", 0.0)
            for p in placements
        )
        max_weight_kg = pallet.get("max_weight_kg") or float("inf")
        status_lines = [
            f"**Packed: {n_placed} / {total_requested}** items",
            f"**Weight:** {total_weight_placed:.1f} kg placed",
            f"**Bin max weight:** {max_weight_kg:.0f} kg" if max_weight_kg != float("inf") else "**Bin max weight:** —",
        ]
        unplaced = response.get("unplaced") or []
        if unplaced:
            status_lines.append("")
            status_lines.append("**Why some items were not placed:**")
            for u in unplaced:
                reason = u.get("reason", "no_space")
                label = UNPLACED_REASON_LABELS.get(reason, reason)
                status_lines.append(f"- **{u.get('sku_id', '?')}** ({u.get('quantity_unplaced', 0)} not placed): {label}")
        status_lines.append("")
        status_lines.append("*Rotate the 3D plot to inspect.*")
        status_msg = "\n".join(status_lines)
        # Build item_labels and fragile/non-stackable sets for viz
        item_labels: Dict[int, str] = {}
        non_stackable_ids: set = set()
        fragile_ids: set = set()
        for p in placements:
            meta = item_meta.get(p.item_id, {})
            orig = meta.get("orig_box", {})
            if not orig.get("stackable", True):
                non_stackable_ids.add(p.item_id)
            if orig.get("fragile", False):
                fragile_ids.add(p.item_id)
            tags = []
            if orig.get("fragile"):
                tags.append("fragile")
            if not orig.get("stackable", True):
                tags.append("non-stackable")
            if orig.get("strict_upright"):
                tags.append("upright")
            tag_str = f" [{' | '.join(tags)}]" if tags else ""
            item_labels[p.item_id] = f"Item {p.item_id}{tag_str}"

        kpi = response.get("placements")  # hackathon response structure
        fig = build_figure(
            container,
            placements,
            kpi_scores=None,
            title="GENPACK — 3D packing",
            item_labels=item_labels,
            legend_lines=["Black dotted: non-stackable", "Red dashed: fragile"],
            non_stackable_ids=non_stackable_ids or None,
            fragile_ids=fragile_ids or None,
        )
        return fig, status_msg
    except Exception as e:
        logging.exception("Pack failed")
        return None, f"Packing failed: **{e!r}**"


def _format_block(k: int, b: Dict[str, Any]) -> str:
    u = "✓" if b.get("strict_upright") else "✗"
    f = "✓" if b.get("fragile") else "✗"
    s = "✓" if b.get("stackable") else "✗"
    w = b.get("weight_kg", 10.0)
    return (
        f"📦 **Set {k}**  ·  {b['length_mm']:.0f}×{b['width_mm']:.0f}×{b['height_mm']:.0f} mm  ·  "
        f"**{b['quantity']}** pcs  ·  **{w:.1f} kg** each  ·  upright {u}  fragile {f}  stackable {s}"
    )


def _block_updates(box_sets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return accordion + markdown updates per block (2 per slot): visible+label, then content."""
    import gradio as gr
    n = len(box_sets)
    out = []
    for i in range(MAX_BOX_SET_BLOCKS):
        if i < n:
            out.append(gr.update(visible=True, label=f"📦 Set {i + 1}"))
            out.append(gr.update(value=_format_block(i + 1, box_sets[i])))
        else:
            out.append(gr.update(visible=False))
            out.append(gr.update(value=""))
    return out


def _summary_text(box_sets: List[Dict[str, Any]]) -> str:
    if not box_sets:
        return "*Add box sets below; each will appear as its own block with a Remove button.*"
    total_qty = sum(b["quantity"] for b in box_sets)
    total_kg = sum(b.get("weight_kg", 10.0) * b["quantity"] for b in box_sets)
    return f"**{len(box_sets)}** box type(s) · **{total_qty}** items · **{total_kg:.1f} kg** total. Remove any block with 🗑."


def add_box_set(
    length_mm: float,
    width_mm: float,
    height_mm: float,
    quantity: float,
    weight_kg: float,
    strict_upright: bool,
    fragile: bool,
    stackable: bool,
    box_sets: List[Dict[str, Any]],
):
    if not quantity or quantity < 1:
        return box_sets, _summary_text(box_sets), *_block_updates(box_sets)
    if not all((length_mm and length_mm > 0, width_mm and width_mm > 0, height_mm and height_mm > 0)):
        return box_sets, _summary_text(box_sets), *_block_updates(box_sets)
    w = weight_kg if weight_kg is not None and weight_kg > 0 else 10.0
    new_set = {
        "length_mm": float(length_mm),
        "width_mm": float(width_mm),
        "height_mm": float(height_mm),
        "quantity": int(quantity),
        "weight_kg": float(w),
        "strict_upright": strict_upright,
        "fragile": fragile,
        "stackable": stackable,
    }
    updated = box_sets + [new_set]
    return updated, _summary_text(updated), *_block_updates(updated)


def remove_box_set(box_sets: List[Dict[str, Any]], index: int):
    if index < 0 or index >= len(box_sets):
        return box_sets, _summary_text(box_sets), *_block_updates(box_sets)
    updated = box_sets[:index] + box_sets[index + 1:]
    return updated, _summary_text(updated), *_block_updates(updated)


def clear_all() -> Tuple[List[Dict[str, Any]], str, Any]:
    return [], "Cleared. Add box sets and click Pack.", None


def build_ui():
    import gradio as gr

    block_css = """
    .box-set-card { border: 1px solid #c4d0e0 !important; border-radius: 10px !important;
                    margin-bottom: 10px !important; overflow: hidden;
                    background: linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%) !important;
                    box-shadow: 0 1px 4px rgba(0,0,0,0.08) !important; }
    .box-set-card > .label-wrap { padding: 10px 14px !important; font-weight: 600 !important; }
    .box-set-card .form { padding: 8px 14px 12px !important; }
    """
    with gr.Blocks(title="GENPACK 3D Bin Packing", theme=gr.themes.Soft(), css=block_css) as app:
        gr.Markdown("# GENPACK — 3D Bin Packing")
        box_sets_state = gr.State(value=[])

        with gr.Row():
            with gr.Column(scale=1):
                preset = gr.Radio(
                    choices=["EUR 1200×800", "EUR 1200×1000", "US 48×40 in", "Custom"],
                    value="EUR 1200×800",
                    label="Pallet / bin",
                )
                pallet_max_weight_hint = gr.Markdown(
                    value="**Max weight:** 1000 kg",
                    elem_id="pallet_weight_hint",
                )
                with gr.Row():
                    custom_length = gr.Number(value=1200, label="Length (mm)", minimum=1, visible=False)
                    custom_width = gr.Number(value=800, label="Width (mm)", minimum=1, visible=False)
                with gr.Row():
                    custom_height = gr.Number(value=1800, label="Max height (mm)", minimum=1, visible=False)
                    custom_weight = gr.Number(value=1000.0, label="Max weight (kg)", minimum=0.1, visible=False)

                def toggle_custom(choice):
                    vis = choice == "Custom"
                    if not vis:
                        w = PALLETS.get(choice, PALLETS["EUR 1200×800"]).get("max_weight_kg", 1000)
                        weight_hint = f"**Max weight:** {w:.0f} kg"
                    else:
                        weight_hint = "**Max weight:** set below (custom bin)"
                    return (
                        gr.update(visible=vis),
                        gr.update(visible=vis),
                        gr.update(visible=vis),
                        gr.update(visible=vis),
                        weight_hint,
                    )

                preset.change(
                    toggle_custom,
                    inputs=[preset],
                    outputs=[
                        custom_length,
                        custom_width,
                        custom_height,
                        custom_weight,
                        pallet_max_weight_hint,
                    ],
                )

                gr.Markdown("---\n### Box sets")
                box_sets_summary = gr.Markdown(value=_summary_text([]))

                # Each added box set in its own card-style block with Remove button
                block_accordions = []
                for i in range(MAX_BOX_SET_BLOCKS):
                    with gr.Accordion("", visible=False, elem_classes=["box-set-card"]) as acc:
                        with gr.Row():
                            block_md = gr.Markdown("", elem_id=f"block_md_{i}")
                            rm_btn = gr.Button("🗑 Remove", size="sm", variant="secondary")
                        block_accordions.append((acc, block_md, rm_btn))

                gr.Markdown("**New box type** (then click ➕ Add box set)")
                with gr.Row():
                    curr_length = gr.Number(value=300, label="Length (mm)", minimum=1, precision=0)
                    curr_width = gr.Number(value=400, label="Width (mm)", minimum=1, precision=0)
                    curr_height = gr.Number(value=300, label="Height (mm)", minimum=1, precision=0)
                    curr_quantity = gr.Number(value=10, label="Quantity", minimum=1, precision=0)
                with gr.Row():
                    curr_weight = gr.Number(value=10.0, label="Weight (kg) per box", minimum=0.01, precision=2)
                with gr.Row():
                    curr_upright = gr.Checkbox(value=True, label="Strict upright")
                    curr_fragile = gr.Checkbox(value=False, label="Fragile")
                    curr_stackable = gr.Checkbox(value=True, label="Stackable")
                add_btn = gr.Button("➕ Add box set")

                add_outputs = [box_sets_state, box_sets_summary] + [a[0] for a in block_accordions] + [a[1] for a in block_accordions]
                add_btn.click(
                    add_box_set,
                    inputs=[
                        curr_length,
                        curr_width,
                        curr_height,
                        curr_quantity,
                        curr_weight,
                        curr_upright,
                        curr_fragile,
                        curr_stackable,
                        box_sets_state,
                    ],
                    outputs=add_outputs,
                )

                # Wire each block's Remove button
                for i in range(MAX_BOX_SET_BLOCKS):
                    rm_btn = block_accordions[i][2]
                    rm_btn.click(
                        lambda s, idx=i: remove_box_set(s, idx),
                        inputs=[box_sets_state],
                        outputs=add_outputs,
                    )

                with gr.Row():
                    pack_btn = gr.Button("📦 Pack", variant="primary")
                    fast_cb = gr.Checkbox(value=True, label="Fast mode (faster, slightly lower quality)")
                clear_btn = gr.Button("🗑 Clear all")

            with gr.Column(scale=2):
                plot_out = gr.Plot(label="3D packing result")
                status = gr.Markdown(value="")

        pack_btn.click(
            run_pack_and_plot,
            inputs=[
                preset,
                custom_length,
                custom_width,
                custom_height,
                custom_weight,
                box_sets_state,
                fast_cb,
            ],
            outputs=[plot_out, status],
        )

        def do_clear():
            state, summary, _ = clear_all()
            return state, summary, None, "Cleared. Add box sets and click Pack.", *_block_updates([])

        clear_btn.click(
            do_clear,
            inputs=[],
            outputs=[box_sets_state, box_sets_summary, plot_out, status]
            + [a[0] for a in block_accordions]
            + [a[1] for a in block_accordions],
        )

    return app


if __name__ == "__main__":
    import gradio as gr  # Lazy at main so script can be imported without gradio deps
    app = build_ui()
    app.launch(server_name="0.0.0.0", server_port=7860)
