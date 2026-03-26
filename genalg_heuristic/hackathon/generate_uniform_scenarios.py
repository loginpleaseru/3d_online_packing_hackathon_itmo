#!/usr/bin/env python3
"""
Generate hackathon-format scenarios where items are uniform (1 shape) or 2–3 shapes
and counts are computed so they fill the bin (exact division, no splitting logic).

Inspired by hackathon/generator_orig.py: pallets list, scenario types, simplified box shapes.

Usage:
  python hackathon/generate_uniform_scenarios.py --out-dir hackathon/generated_uniform
  python hackathon/generate_uniform_scenarios.py --out-dir out --single-only
  python hackathon/generate_uniform_scenarios.py --out-dir out --multi-only
  python hackathon/generate_uniform_scenarios.py --list   # print scenario types

Output: writes request.json (and optional metadata) per scenario under out-dir.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ==============================
# Pallets (same idea as generator_orig)
# ==============================

PALLETS: List[Dict[str, Any]] = [
    {
        "type_id": "EUR_1200x800",
        "length_mm": 1200,
        "width_mm": 800,
        "max_height_mm": 1800,
        "max_weight_kg": 1000.0,
    },
    {
        "type_id": "EUR_1200x1000",
        "length_mm": 1200,
        "width_mm": 1000,
        "max_height_mm": 2000,
        "max_weight_kg": 1000.0,
    },
    {
        "type_id": "US_48x40",
        "length_mm": 1219,
        "width_mm": 1016,
        "max_height_mm": 2000,
        "max_weight_kg": 1000.0,
    },
]

DEFAULT_PALLET = PALLETS[0]

# ==============================
# Simplified box shapes (l, w, h) that divide at least one pallet
# Used to build single-shape and multi-shape scenarios
# ==============================

# (length_mm, width_mm, height_mm) — divisors for EUR 1200x800x1800
UNIFORM_BOX_SHAPES_EUR_800: List[Tuple[int, int, int]] = [
    (300, 400, 300),   # 4*2*6 = 48
    (200, 200, 300),   # 6*4*6 = 144
    (400, 400, 300),   # 3*2*6 = 36
    (200, 400, 300),   # 6*2*6 = 72
    (400, 200, 300),   # 3*4*6 = 72
    (300, 200, 300),   # 4*4*6 = 96
    (600, 400, 300),   # 2*2*6 = 24
    (600, 800, 300),   # 2*1*6 = 12 (large footprint)
    (240, 400, 360),   # 5*2*5 = 50
    (400, 400, 450),   # 3*2*4 = 24
    (150, 200, 300),   # 8*4*6 = 192
    (200, 400, 450),   # 6*2*4 = 48
    (300, 400, 450),   # 4*2*4 = 32
    (1200, 800, 300),  # 1*1*6 = 6 (single layer full pallet)
]

# Divisors for EUR 1200x1000x2000
UNIFORM_BOX_SHAPES_EUR_1000: List[Tuple[int, int, int]] = [
    (300, 500, 400),   # 4*2*5 = 40
    (400, 500, 400),   # 3*2*5 = 30
    (200, 200, 500),   # 6*5*4 = 120
    (600, 500, 400),   # 2*2*5 = 20
    (300, 250, 400),   # 4*4*5 = 80
    (400, 400, 500),   # 3*2.5->2*4 = 24 (250 doesn't divide 1000)
    (240, 500, 400),   # 5*2*5 = 50
]

# US 1219x1016x2000 — use divisors that fit (approximate)
UNIFORM_BOX_SHAPES_US: List[Tuple[int, int, int]] = [
    (300, 400, 400),   # 4*2*5 = 40 (1219/300~4, 1016/400~2, 2000/400=5)
    (400, 508, 400),   # 3*2*5 = 30 (1016/508=2)
]


def get_pallet(pallet_id: Optional[str] = None) -> Dict[str, Any]:
    """Return pallet dict by type_id or default."""
    if pallet_id is None:
        return {**DEFAULT_PALLET}
    for p in PALLETS:
        if p["type_id"] == pallet_id:
            return {**p}
    return {**DEFAULT_PALLET}


def _box(
    sku_id: str,
    length_mm: int,
    width_mm: int,
    height_mm: int,
    quantity: int,
    weight_kg: float = 10.0,
    strict_upright: bool = True,
    stackable: bool = True,
    fragile: bool = False,
    description: str = "",
) -> Dict[str, Any]:
    return {
        "sku_id": sku_id,
        "description": description or f"Box {length_mm}x{width_mm}x{height_mm}",
        "length_mm": length_mm,
        "width_mm": width_mm,
        "height_mm": height_mm,
        "weight_kg": weight_kg,
        "quantity": quantity,
        "strict_upright": strict_upright,
        "fragile": fragile,
        "stackable": stackable,
    }


def generate_single_shape(
    pallet: Dict[str, Any],
    box_l: int,
    box_w: int,
    box_h: int,
    task_id: str = "uniform_single",
) -> Dict[str, Any]:
    """
    One box type that divides the bin exactly. Quantity = (L/l) * (W/w) * (H/h).
    """
    L = int(pallet["length_mm"])
    W = int(pallet["width_mm"])
    H = int(pallet["max_height_mm"])

    if L % box_l != 0 or W % box_w != 0 or H % box_h != 0:
        raise ValueError(
            f"Box {box_l}x{box_w}x{box_h} does not divide pallet {L}x{W}x{H}: "
            f"L%l={L % box_l} W%w={W % box_w} H%h={H % box_h}"
        )

    nx = L // box_l
    ny = W // box_w
    nz = H // box_h
    quantity = nx * ny * nz

    return {
        "task_id": task_id,
        "pallet": pallet,
        "boxes": [
            _box(
                "SKU-UNI",
                box_l, box_w, box_h,
                quantity=quantity,
                description=f"Uniform {box_l}x{box_w}x{box_h} (fills bin: {nx}x{ny}x{nz})",
            )
        ],
    }


def generate_two_three_shapes(
    pallet: Dict[str, Any],
    task_id: str = "uniform_multi",
) -> Dict[str, Any]:
    """
    2–3 box types that share the same height and divide the footprint;
    total quantity fills the bin (by area then layers).
    Example: height 300 → 6 layers; layer 1: type A 400x400 (2*2), type B 400x400 (2*2).
    Simpler: two sizes that each divide the bin, e.g. 300x400x300 (4*2*6) + 200x400x300 (6*2*6).
    We use one layer height and two footprint sizes that partition the layer.
    """
    L = int(pallet["length_mm"])
    W = int(pallet["width_mm"])
    H = int(pallet["max_height_mm"])

    # Same layer height for all
    h = 300
    if H % h != 0:
        h = 200  # fallback
    if H % h != 0:
        h = 450
    nz = H // h

    # Type A: 400x400 (fits 3*2 in 1200x800)
    la, wa = 400, 400
    if L % la != 0 or W % wa != 0:
        la, wa = 300, 400  # 4*2
    nxa, nya = L // la, W // wa
    qty_a = nxa * nya * nz

    # Type B: 300x400 (fits 4*2)
    lb, wb = 300, 400
    if L % lb != 0 or W % wb != 0:
        lb, wb = 400, 200  # 3*4
    nxb, nyb = L // lb, W // wb
    qty_b = nxb * nyb * nz

    # Don't double-fill: use half the layer for A, half for B by taking smaller count
    # so total volume ≤ bin. E.g. use one type per layer or partition footprint.
    # Simpler: two box types that each divide the bin; we use 50% of layers for A, 50% for B.
    qty_a = nxa * nya * (nz // 2)
    qty_b = nxb * nyb * (nz - nz // 2)

    return {
        "task_id": task_id,
        "pallet": pallet,
        "boxes": [
            _box("SKU-A", la, wa, h, quantity=qty_a, description=f"Type A {la}x{wa}x{h}"),
            _box("SKU-B", lb, wb, h, quantity=qty_b, description=f"Type B {lb}x{wb}x{h}"),
        ],
    }


def generate_three_shapes(
    pallet: Dict[str, Any],
    task_id: str = "uniform_three",
) -> Dict[str, Any]:
    """
    Three box types, same height; counts chosen so total volume ≈ bin volume.
    """
    L = int(pallet["length_mm"])
    W = int(pallet["width_mm"])
    H = int(pallet["max_height_mm"])

    h = 360
    if H % h != 0:
        h = 300
    if H % h != 0:
        h = 450
    nz = H // h

    # Three sizes that divide the layer
    # A: 300x400, B: 400x400, C: 240x400
    specs = [
        (300, 400),
        (400, 400),
        (240, 400),
    ]
    boxes = []
    layers_per_type = nz // 3
    remainder = nz - 3 * layers_per_type

    for i, (l, w) in enumerate(specs):
        if L % l != 0 or W % w != 0:
            continue
        nx, ny = L // l, W // w
        layers = layers_per_type + (1 if i < remainder else 0)
        qty = nx * ny * layers
        if qty <= 0:
            continue
        boxes.append(
            _box(
                f"SKU-{chr(65+i)}",
                l, w, h,
                quantity=qty,
                description=f"Type {chr(65+i)} {l}x{w}x{h}",
            )
        )

    if len(boxes) < 2:
        # Fallback: one size only
        l, w = 300, 400
        nx, ny = L // l, W // w
        return generate_single_shape(pallet, l, w, h, task_id=task_id)

    return {
        "task_id": task_id,
        "pallet": pallet,
        "boxes": boxes,
    }


# ==============================
# Scenario registry (like generator_orig scenario_type)
# ==============================

def _single_for_pallet(
    pallet: Dict[str, Any],
    box_l: int, box_w: int, box_h: int,
    task_id: str,
    sku: str = "SKU-UNI",
) -> Dict[str, Any]:
    """One box type that divides the bin exactly."""
    L = int(pallet["length_mm"])
    W = int(pallet["width_mm"])
    H = int(pallet["max_height_mm"])
    if L % box_l != 0 or W % box_w != 0 or H % box_h != 0:
        raise ValueError(f"Box {box_l}x{box_w}x{box_h} does not divide {L}x{W}x{H}")
    nx, ny, nz = L // box_l, W // box_w, H // box_h
    qty = nx * ny * nz
    return {
        "task_id": task_id,
        "pallet": pallet,
        "boxes": [
            _box(
                sku, box_l, box_w, box_h,
                quantity=qty,
                description=f"Uniform {box_l}x{box_w}x{box_h} ({nx}x{ny}x{nz})",
            )
        ],
    }


# Scenario type -> (pallet_id or None, list of (l,w,h) for single, or "two" / "three" for multi)
UNIFORM_SCENARIO_SPECS: List[Tuple[str, Optional[str], Any]] = [
    # single-shape on EUR 1200x800
    ("uniform_single_300x400x300", None, (300, 400, 300)),
    ("uniform_single_200x200x300", None, (200, 200, 300)),
    ("uniform_single_400x400x300", None, (400, 400, 300)),
    ("uniform_single_200x400x300", None, (200, 400, 300)),
    ("uniform_single_600x400x300", None, (600, 400, 300)),
    ("uniform_single_150x200x300", None, (150, 200, 300)),
    ("uniform_single_240x400x360", None, (240, 400, 360)),
    ("uniform_single_1200x800x300", None, (1200, 800, 300)),
    # single on EUR 1200x1000
    ("uniform_single_eur1000_300x500x400", "EUR_1200x1000", (300, 500, 400)),
    ("uniform_single_eur1000_200x200x500", "EUR_1200x1000", (200, 200, 500)),
    # two / three shapes (use default pallet)
    ("uniform_two", None, "two"),
    ("uniform_three", None, "three"),
]


def generate_uniform_scenario(
    task_id: str,
    scenario_type: str,
    pallet_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generate one uniform scenario by type (inspired by generator_orig.generate_scenario).
    scenario_type can be a key from UNIFORM_SCENARIO_SPECS or a spec key from that list.
    """
    spec = next((s for s in UNIFORM_SCENARIO_SPECS if s[0] == scenario_type), None)
    if spec is None:
        raise ValueError(f"Unknown scenario_type: {scenario_type}. Known: {[s[0] for s in UNIFORM_SCENARIO_SPECS]}")
    _task_id, pid, payload = spec
    pallet = get_pallet(pallet_id or pid)

    if payload == "two":
        return generate_two_three_shapes(pallet, task_id=task_id or _task_id)
    if payload == "three":
        return generate_three_shapes(pallet, task_id=task_id or _task_id)
    # single shape (l, w, h)
    box_l, box_w, box_h = payload
    return _single_for_pallet(pallet, box_l, box_w, box_h, task_id=task_id or _task_id)


def list_scenario_types() -> List[str]:
    """Return all registered scenario type ids (for tests and CLI)."""
    return [s[0] for s in UNIFORM_SCENARIO_SPECS]


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate uniform / 2–3 shape fill-the-bin scenarios")
    ap.add_argument("--out-dir", type=Path, default=Path("hackathon/generated_uniform"))
    ap.add_argument("--single-only", action="store_true", help="Only write single-shape scenarios")
    ap.add_argument("--multi-only", action="store_true", help="Only write 2–3 shape scenarios")
    ap.add_argument("--list", action="store_true", help="List scenario types and exit")
    args = ap.parse_args()

    if args.list:
        for st in list_scenario_types():
            print(st)
        return

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for scenario_type in list_scenario_types():
        if args.single_only and scenario_type in ("uniform_two", "uniform_three"):
            continue
        if args.multi_only and scenario_type not in ("uniform_two", "uniform_three"):
            continue
        try:
            request = generate_uniform_scenario(scenario_type, scenario_type)
        except ValueError as e:
            print(f"Skip {scenario_type}: {e}")
            continue
        # Safe dir name: replace spaces and special chars
        dir_name = scenario_type.replace(" ", "_")
        scenario_dir = out_dir / dir_name
        scenario_dir.mkdir(parents=True, exist_ok=True)
        (scenario_dir / "request.json").write_text(
            json.dumps(request, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        n_boxes = len(request["boxes"])
        total_qty = sum(b["quantity"] for b in request["boxes"])
        print(f"Wrote {scenario_dir / 'request.json'} ({n_boxes} type(s), total qty={total_qty})")

    print("Done.")


if __name__ == "__main__":
    main()
