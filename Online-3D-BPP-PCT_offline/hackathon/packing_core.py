from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


Dims = Tuple[int, int, int]


@dataclass(frozen=True)
class PalletSpec:
    length_mm: int
    width_mm: int
    max_height_mm: int
    max_weight_kg: float
    type_id: Optional[str] = None

    @property
    def volume_mm3(self) -> int:
        return self.length_mm * self.width_mm * self.max_height_mm


@dataclass(frozen=True)
class ItemSpec:
    sku_id: str
    description: str
    length_mm: int
    width_mm: int
    height_mm: int
    weight_kg: float
    quantity: int
    strict_upright: bool
    fragile: bool
    stackable: bool

    @property
    def dims(self) -> Dims:
        return (self.length_mm, self.width_mm, self.height_mm)

    @property
    def volume_mm3(self) -> int:
        return self.length_mm * self.width_mm * self.height_mm


@dataclass(frozen=True)
class ItemInstance:
    sku_id: str
    description: str
    instance_index: int
    original_dims: Dims
    weight_kg: float
    strict_upright: bool
    fragile: bool
    stackable: bool

    @property
    def volume_mm3(self) -> int:
        x_dim, y_dim, z_dim = self.original_dims
        return x_dim * y_dim * z_dim


@dataclass(frozen=True)
class Orientation:
    rotation_code: str
    dims: Dims


@dataclass(frozen=True)
class Placement:
    item: ItemInstance
    x_mm: int
    y_mm: int
    z_mm: int
    dims: Dims
    rotation_code: str

    @property
    def length_mm(self) -> int:
        return self.dims[0]

    @property
    def width_mm(self) -> int:
        return self.dims[1]

    @property
    def height_mm(self) -> int:
        return self.dims[2]

    @property
    def x_max(self) -> int:
        return self.x_mm + self.length_mm

    @property
    def y_max(self) -> int:
        return self.y_mm + self.width_mm

    @property
    def z_max(self) -> int:
        return self.z_mm + self.height_mm

    @property
    def base_area_mm2(self) -> int:
        return self.length_mm * self.width_mm

    @property
    def volume_mm3(self) -> int:
        return self.length_mm * self.width_mm * self.height_mm

    def to_response_dict(self) -> Dict[str, Any]:
        return {
            "sku_id": self.item.sku_id,
            "instance_index": self.item.instance_index,
            "position": {
                "x_mm": self.x_mm,
                "y_mm": self.y_mm,
                "z_mm": self.z_mm,
            },
            "dimensions_placed": {
                "length_mm": self.length_mm,
                "width_mm": self.width_mm,
                "height_mm": self.height_mm,
            },
            "rotation_code": self.rotation_code,
        }


ROTATION_CODES: Tuple[Tuple[str, Tuple[int, int, int]], ...] = (
    ("LWH", (0, 1, 2)),
    ("LHW", (0, 2, 1)),
    ("WLH", (1, 0, 2)),
    ("WHL", (1, 2, 0)),
    ("HLW", (2, 0, 1)),
    ("HWL", (2, 1, 0)),
)


def parse_request(request: Dict[str, Any]) -> Tuple[str, PalletSpec, List[ItemSpec]]:
    pallet_raw = request["pallet"]
    pallet = PalletSpec(
        length_mm=int(pallet_raw["length_mm"]),
        width_mm=int(pallet_raw["width_mm"]),
        max_height_mm=int(pallet_raw["max_height_mm"]),
        max_weight_kg=float(pallet_raw["max_weight_kg"]),
        type_id=pallet_raw.get("type_id"),
    )
    items = [
        ItemSpec(
            sku_id=box["sku_id"],
            description=box.get("description", box["sku_id"]),
            length_mm=int(box["length_mm"]),
            width_mm=int(box["width_mm"]),
            height_mm=int(box["height_mm"]),
            weight_kg=float(box["weight_kg"]),
            quantity=int(box["quantity"]),
            strict_upright=bool(box.get("strict_upright", False)),
            fragile=bool(box.get("fragile", False)),
            stackable=bool(box.get("stackable", True)),
        )
        for box in request["boxes"]
    ]
    return request["task_id"], pallet, items


def expand_item_specs(items: Sequence[ItemSpec]) -> List[ItemInstance]:
    instances: List[ItemInstance] = []
    for item in items:
        for instance_index in range(item.quantity):
            instances.append(
                ItemInstance(
                    sku_id=item.sku_id,
                    description=item.description,
                    instance_index=instance_index,
                    original_dims=item.dims,
                    weight_kg=item.weight_kg,
                    strict_upright=item.strict_upright,
                    fragile=item.fragile,
                    stackable=item.stackable,
                )
            )
    return instances


def legal_orientations(item: ItemInstance) -> List[Orientation]:
    orientations: List[Orientation] = []
    seen = set()
    for rotation_code, axes in ROTATION_CODES:
        dims = tuple(item.original_dims[idx] for idx in axes)
        if item.strict_upright and dims[2] != item.original_dims[2]:
            continue
        if dims in seen:
            continue
        seen.add(dims)
        orientations.append(Orientation(rotation_code=rotation_code, dims=dims))
    return orientations


def overlap_1d(a_min: int, a_max: int, b_min: int, b_max: int) -> int:
    return max(0, min(a_max, b_max) - max(a_min, b_min))


def overlap_xy(first: Placement, second: Placement) -> int:
    return overlap_1d(first.x_mm, first.x_max, second.x_mm, second.x_max) * overlap_1d(
        first.y_mm, first.y_max, second.y_mm, second.y_max
    )


def collides(first: Placement, second: Placement) -> bool:
    return (
        overlap_1d(first.x_mm, first.x_max, second.x_mm, second.x_max) > 0
        and overlap_1d(first.y_mm, first.y_max, second.y_mm, second.y_max) > 0
        and overlap_1d(first.z_mm, first.z_max, second.z_mm, second.z_max) > 0
    )


def support_area(candidate: Placement, placed: Sequence[Placement]) -> int:
    if candidate.z_mm == 0:
        return candidate.base_area_mm2
    area = 0
    for other in placed:
        if other.z_max == candidate.z_mm:
            area += overlap_xy(candidate, other)
    return area


def boxes_above(base: Placement, placed: Iterable[Placement]) -> List[Placement]:
    return [
        other
        for other in placed
        if other.z_mm >= base.z_max and overlap_xy(base, other) > 0
    ]


def direct_boxes_on_top(base: Placement, placed: Iterable[Placement]) -> List[Placement]:
    return [
        other
        for other in placed
        if other.z_mm == base.z_max and overlap_xy(base, other) > 0
    ]


def can_place(
    pallet: PalletSpec,
    placed: Sequence[Placement],
    candidate: Placement,
    current_weight_kg: float,
    *,
    fragile_as_hard: bool = True,
) -> Tuple[bool, Optional[str]]:
    if candidate.x_mm < 0 or candidate.y_mm < 0 or candidate.z_mm < 0:
        return False, "negative_position"
    if candidate.x_max > pallet.length_mm:
        return False, "length_limit_exceeded"
    if candidate.y_max > pallet.width_mm:
        return False, "width_limit_exceeded"
    if candidate.z_max > pallet.max_height_mm:
        return False, "height_limit_exceeded"
    if current_weight_kg + candidate.item.weight_kg > pallet.max_weight_kg + 1e-9:
        return False, "weight_limit_exceeded"

    for other in placed:
        if collides(candidate, other):
            return False, "collision"

    if candidate.item.strict_upright and candidate.height_mm != candidate.item.original_dims[2]:
        return False, "strict_upright"

    if candidate.z_mm > 0:
        area = support_area(candidate, placed)
        if candidate.base_area_mm2 == 0 or area / candidate.base_area_mm2 < 0.6:
            return False, "insufficient_support"

    for other in placed:
        if not other.item.stackable and candidate.z_mm >= other.z_max and overlap_xy(candidate, other) > 0:
            return False, "stackable_violation"
        if not candidate.item.stackable and other.z_mm >= candidate.z_max and overlap_xy(candidate, other) > 0:
            return False, "stackable_violation"

    if fragile_as_hard:
        for other in placed:
            if candidate.item.weight_kg > 2.0 and other.item.fragile and candidate.z_mm == other.z_max and overlap_xy(candidate, other) > 0:
                return False, "fragile_violation"
            if other.item.weight_kg > 2.0 and candidate.item.fragile and other.z_mm == candidate.z_max and overlap_xy(candidate, other) > 0:
                return False, "fragile_violation"

    return True, None


def estimate_fragility_violations(placed: Sequence[Placement]) -> int:
    violations = 0
    for top in placed:
        if top.item.weight_kg <= 2.0:
            continue
        for bottom in placed:
            if not bottom.item.fragile:
                continue
            if top.z_mm == bottom.z_max and overlap_xy(top, bottom) > 0:
                violations += 1
    return violations


def build_unplaced_entries(
    pallet: PalletSpec,
    placements: Sequence[Placement],
    remaining: Sequence[ItemInstance],
    current_weight_kg: float,
) -> List[Dict[str, Any]]:
    unplaced: List[Dict[str, Any]] = []
    for item in remaining:
        reason = "no_space"
        if current_weight_kg + item.weight_kg > pallet.max_weight_kg + 1e-9:
            reason = "weight_limit_exceeded"
        elif min(item.original_dims) > pallet.max_height_mm:
            reason = "height_limit_exceeded"
        unplaced.append(
            {
                "sku_id": item.sku_id,
                "quantity_unplaced": 1,
                "reason": reason,
            }
        )
    return _merge_unplaced_entries(unplaced)


def _merge_unplaced_entries(entries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for entry in entries:
        key = (entry["sku_id"], entry["reason"])
        if key not in merged:
            merged[key] = dict(entry)
        else:
            merged[key]["quantity_unplaced"] += entry["quantity_unplaced"]
    return list(merged.values())


def placement_sort_key(placement: Placement) -> Tuple[int, int, int, str, int]:
    return (
        placement.z_mm,
        placement.y_mm,
        placement.x_mm,
        placement.item.sku_id,
        placement.item.instance_index,
    )


def placements_to_response(
    task_id: str,
    placements: Sequence[Placement],
    remaining: Sequence[ItemInstance],
    solve_time_ms: int,
    pallet: PalletSpec,
) -> Dict[str, Any]:
    sorted_placements = sorted(placements, key=placement_sort_key)
    total_weight = sum(placement.item.weight_kg for placement in sorted_placements)
    return {
        "task_id": task_id,
        "solver_version": "hackathon-single-bin-1.0.0",
        "solve_time_ms": int(solve_time_ms),
        "placements": [placement.to_response_dict() for placement in sorted_placements],
        "unplaced": build_unplaced_entries(pallet, sorted_placements, remaining, total_weight),
    }


def score_signature(
    pallet: PalletSpec,
    placements: Sequence[Placement],
    total_items: int,
    elapsed_ms: int,
) -> Dict[str, float]:
    placed_volume = sum(placement.volume_mm3 for placement in placements)
    placed_items = len(placements)
    volume_utilization = placed_volume / pallet.volume_mm3 if pallet.volume_mm3 else 0.0
    item_coverage = placed_items / total_items if total_items else 0.0
    fragility_score = max(0.0, 1.0 - 0.05 * estimate_fragility_violations(placements))
    if elapsed_ms <= 1000:
        time_score = 1.0
    elif elapsed_ms <= 5000:
        time_score = 0.7
    elif elapsed_ms <= 30000:
        time_score = 0.3
    else:
        time_score = 0.0
    final_score = (
        0.50 * volume_utilization
        + 0.30 * item_coverage
        + 0.10 * fragility_score
        + 0.10 * time_score
    )
    return {
        "volume_utilization": volume_utilization,
        "item_coverage": item_coverage,
        "fragility_score": fragility_score,
        "time_score": time_score,
        "final_score": final_score,
    }
