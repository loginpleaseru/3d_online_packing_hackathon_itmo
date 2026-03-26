"""
hackathon/solve.py — Hackathon-format adapter for the GENPACK pipeline.

Reads a hackathon-format request JSON, converts it to internal GENPACK types,
runs the single-bin packing pipeline, converts results back to hackathon format,
saves the response JSON and an interactive 3D visualization.

Usage:
    python hackathon/solve.py --input request.json [--validate] [--out-dir results/]

Rotation code mapping (internal idx → hackathon code):
    Item fields: width=length_mm (L), height=width_mm (W), depth=height_mm (H)
    Permutation (_ROTATION_PERMUTATIONS) maps (W_idx, H_idx, D_idx):
        0: (0,1,2) → placed (L, W, H) → X=L Y=W Z=H → LWH
        1: (0,2,1) → placed (L, H, W) → X=L Y=H Z=W → LHW
        2: (1,0,2) → placed (W, L, H) → X=W Y=L Z=H → WLH
        3: (1,2,0) → placed (W, H, L) → X=W Y=H Z=L → WHL
        4: (2,0,1) → placed (H, L, W) → X=H Y=L Z=W → HLW
        5: (2,1,0) → placed (H, W, L) → X=H Y=W Z=L → HWL

strict_upright validator check: z_max - z_min == orig_height_mm
  → only rotations 0 (LWH) and 2 (WLH) keep D=height_mm in Z → allowed_rotations=[0,2]

stackable=False: nothing may be placed on top of this box.  We sort non-stackable
  items last (so they naturally end up at the top) and remove any violations at output.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Path setup — allow importing from genpack root when run as a script
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SCRIPT_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

try:
    import torch
except Exception:  # pragma: no cover - optional runtime dependency
    torch = None

try:
    import model as gopt_model
except Exception:  # pragma: no cover - optional runtime dependency
    gopt_model = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("hackathon.solve")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

@dataclass
class Container:
    width: float
    height: float
    depth: float
    max_weight: float

    def volume(self) -> float:
        return self.width * self.height * self.depth


@dataclass
class Item:
    id: int
    width: float
    height: float
    depth: float
    weight: float
    allowed_rotations: List[int]


@dataclass
class Placement:
    item_id: int
    x: float
    y: float
    z: float
    w: float
    h: float
    d: float
    rotation: int
    weight: float


# The hackathon validator requires ≥60% base support
HACKATHON_SUPPORT_THRESHOLD = 0.60

ROTATION_CODE_MAP: Dict[int, str] = {
    0: "LWH",
    1: "LHW",
    2: "WLH",
    3: "WHL",
    4: "HLW",
    5: "HWL",
}

# Only rotations that keep original height_mm in the Z-axis (for strict_upright)
UPRIGHT_ALLOWED_ROTATIONS = [0, 2]
ALL_ROTATIONS = [0, 1, 2, 3, 4, 5]

SOLVER_VERSION = "2.1.0"
TRANSFORMER_POLICY_PATH = os.path.join(_ROOT_DIR, "pretrained", "policy_step_final.pth")
TRANSFORMER_GRID_SIZE = 10
TRANSFORMER_SCORE_CHUNK = 80
RECOVERY_SORT_MODES: Tuple[str, ...] = ("hybrid", "coverage", "density")
PROXY_WEIGHT_VOLUME = 0.50
PROXY_WEIGHT_COVERAGE = 0.30
PROXY_WEIGHT_FRAGILITY = 0.10
FRAGILITY_PENALTY_STEP = 0.05
REPLACEMENT_MAX_ROUNDS = 2
REPLACEMENT_CANDIDATE_LIMIT = 6
REPLACEMENT_PAIR_CANDIDATE_LIMIT = 3
TRANSFORMER_MODEL_KWARGS: Dict[str, Any] = {
    "k_placement": TRANSFORMER_SCORE_CHUNK,
    "box_max_size": 5,
    "container_size": [TRANSFORMER_GRID_SIZE, TRANSFORMER_GRID_SIZE, TRANSFORMER_GRID_SIZE],
    "embed_size": 128,
    "num_layers": 3,
    "forward_expansion": 2,
    "heads": 1,
    "dropout": 0.0,
    "place_gen": "EMS",
}
_TRANSFORMER_RANKER: Optional["_TransformerPlacementRanker"] = None
_TRANSFORMER_RANKER_INITIALIZED = False


class _TransformerPlacementRanker:
    """Rank exact-feasible placements with the pretrained transformer actor."""

    def __init__(self, checkpoint_path: str) -> None:
        if torch is None or gopt_model is None:
            raise RuntimeError("torch or model.py is unavailable")

        self.device = torch.device("cpu")
        feature_net = gopt_model.ShareNet(
            device=self.device,
            **TRANSFORMER_MODEL_KWARGS,
        )
        self.actor = gopt_model.ActorHead(
            preprocess_net=feature_net,
            embed_size=TRANSFORMER_MODEL_KWARGS["embed_size"],
            padding_mask=False,
            device=self.device,
        ).to(self.device)
        self.actor.eval()
        self._load_actor_weights(checkpoint_path)

    def _load_actor_weights(self, checkpoint_path: str) -> None:
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if isinstance(checkpoint, tuple) and len(checkpoint) == 2:
            checkpoint = checkpoint[0]
        if isinstance(checkpoint, dict) and "model" in checkpoint and isinstance(checkpoint["model"], dict):
            checkpoint = checkpoint["model"]
        if not isinstance(checkpoint, dict):
            raise RuntimeError("Unsupported pretrained checkpoint format")

        actor_state: Dict[str, Any] = {}
        actor_prefixes = ("actor.", "module.actor.", "policy.actor.")
        for key, value in checkpoint.items():
            normalized = key.replace("add_bias.", "").replace("_bias", "bias")
            for prefix in actor_prefixes:
                if normalized.startswith(prefix):
                    stripped = normalized[len(prefix):]
                    actor_state[stripped] = value
                    break

        if not actor_state:
            expected_keys = set(self.actor.state_dict().keys())
            for key, value in checkpoint.items():
                normalized = key.replace("module.", "").replace("add_bias.", "").replace("_bias", "bias")
                if normalized in expected_keys:
                    actor_state[normalized] = value

        if not actor_state:
            raise RuntimeError("No actor weights found in pretrained checkpoint")

        missing, unexpected = self.actor.load_state_dict(actor_state, strict=False)
        if missing:
            raise RuntimeError(f"Missing actor weights: {missing}")
        if unexpected:
            logger.warning(f"Ignoring unexpected actor weights: {unexpected}")

    @staticmethod
    def _scaled(value: float, limit: float) -> float:
        if limit <= 1e-9:
            return 0.0
        return TRANSFORMER_GRID_SIZE * float(value) / float(limit)

    def _build_heightmap(self, container: Container, placements: List[Placement]) -> List[float]:
        heightmap: List[float] = []
        for gx in range(TRANSFORMER_GRID_SIZE):
            x = ((gx + 0.5) / TRANSFORMER_GRID_SIZE) * container.width
            for gy in range(TRANSFORMER_GRID_SIZE):
                y = ((gy + 0.5) / TRANSFORMER_GRID_SIZE) * container.height
                top = 0.0
                for p in placements:
                    if p.x <= x <= p.x + p.w and p.y <= y <= p.y + p.h:
                        top = max(top, p.z + p.d)
                heightmap.append(self._scaled(top, container.depth))
        return heightmap

    def _build_observation(
        self,
        item_dims: Tuple[float, float, float],
        candidate_chunk: List[Placement],
        placements: List[Placement],
        container: Container,
    ) -> List[float]:
        item_w, item_h, item_d = item_dims
        obs: List[float] = self._build_heightmap(container, placements)
        obs.extend([
            self._scaled(item_w, container.width),
            self._scaled(item_h, container.height),
            self._scaled(item_d, container.depth),
            self._scaled(item_w, container.width),
            self._scaled(item_h, container.height),
            self._scaled(item_d, container.depth),
        ])
        for candidate in candidate_chunk:
            obs.extend([
                self._scaled(candidate.x, container.width),
                self._scaled(candidate.y, container.height),
                self._scaled(candidate.z, container.depth),
                self._scaled(candidate.x + candidate.w, container.width),
                self._scaled(candidate.y + candidate.h, container.height),
                self._scaled(candidate.z + candidate.d, container.depth),
            ])
        return obs

    def best_candidate(
        self,
        candidates: List[Placement],
        placements: List[Placement],
        container: Container,
    ) -> Tuple[Optional[Placement], float]:
        if not candidates:
            return None, float("-inf")

        best_candidate: Optional[Placement] = None
        best_score = float("-inf")
        item_dims = (candidates[0].w, candidates[0].h, candidates[0].d)

        with torch.no_grad():
            for start in range(0, len(candidates), TRANSFORMER_SCORE_CHUNK):
                chunk = candidates[start:start + TRANSFORMER_SCORE_CHUNK]
                obs = self._build_observation(item_dims, chunk, placements, container)
                obs_tensor = torch.as_tensor([obs], dtype=torch.float32, device=self.device)
                item_embedding, ems_embedding, _ = self.actor.preprocess(obs_tensor, None, None)
                item_embedding = self.actor.layer_1(item_embedding)[:, :1, :]
                ems_embedding = self.actor.layer_2(ems_embedding).permute(0, 2, 1)
                logits = torch.bmm(item_embedding, ems_embedding).reshape(-1)

                score_tensor, idx_tensor = torch.max(logits, dim=0)
                score = float(score_tensor.item())
                idx = int(idx_tensor.item())
                if score > best_score:
                    best_score = score
                    best_candidate = chunk[idx]

        return best_candidate, best_score


def _get_transformer_ranker() -> Optional[_TransformerPlacementRanker]:
    global _TRANSFORMER_RANKER, _TRANSFORMER_RANKER_INITIALIZED

    if _TRANSFORMER_RANKER_INITIALIZED:
        return _TRANSFORMER_RANKER

    _TRANSFORMER_RANKER_INITIALIZED = True
    if torch is None or gopt_model is None:
        logger.warning("Transformer ranking disabled: torch or model.py is unavailable")
        return None
    if not os.path.exists(TRANSFORMER_POLICY_PATH):
        logger.warning(f"Transformer ranking disabled: checkpoint not found at {TRANSFORMER_POLICY_PATH}")
        return None

    try:
        _TRANSFORMER_RANKER = _TransformerPlacementRanker(TRANSFORMER_POLICY_PATH)
        logger.info(f"Loaded pretrained transformer policy from {TRANSFORMER_POLICY_PATH}")
    except Exception as exc:
        logger.warning(f"Transformer ranking disabled: {exc}")
        _TRANSFORMER_RANKER = None
    return _TRANSFORMER_RANKER


def _select_candidate_with_transformer(
    candidate_groups: List[List[Placement]],
    placements: List[Placement],
    container: Container,
) -> Optional[Placement]:
    fallback: Optional[Placement] = None
    for group in candidate_groups:
        if group:
            fallback = group[0]
            break

    ranker = _get_transformer_ranker()
    if ranker is None:
        return fallback

    best_candidate = fallback
    best_score = float("-inf")
    for group in candidate_groups:
        candidate, score = ranker.best_candidate(group, placements, container)
        if candidate is not None and score > best_score:
            best_candidate = candidate
            best_score = score
    return best_candidate

# ---------------------------------------------------------------------------
# Format conversion: hackathon request → GENPACK internal types
# ---------------------------------------------------------------------------

def _build_container(pallet: Dict[str, Any]) -> Container:
    """Map pallet dict to GENPACK Container.
    Container axes: width=X=length_mm, height=Y=width_mm, depth=Z=max_height_mm."""
    return Container(
        width=float(pallet["length_mm"]),
        height=float(pallet["width_mm"]),
        depth=float(pallet["max_height_mm"]),
        max_weight=float(pallet.get("max_weight_kg", float("inf"))),
    )


def _build_items(
    boxes: List[Dict[str, Any]],
) -> Tuple[List[Item], Dict[int, Dict[str, Any]]]:
    """
    Expand box specs (with quantity) into individual Item instances.
    Non-stackable items are placed at the END of the list so the packer
    places them last — they naturally end up at the top with nothing above.

    Returns:
        items:     flat list of Items, stackable first then non-stackable
        item_meta: mapping item.id → {sku_id, instance_index, orig_box}
    """
    stackable_items: List[Tuple[Item, Dict[str, Any]]] = []
    nonstackable_items: List[Tuple[Item, Dict[str, Any]]] = []
    uid = 0

    for box in boxes:
        qty = int(box.get("quantity", 1))
        strict_upright = bool(box.get("strict_upright", False))
        allowed_rotations = UPRIGHT_ALLOWED_ROTATIONS if strict_upright else ALL_ROTATIONS
        stackable = bool(box.get("stackable", True))

        for instance_idx in range(qty):
            item = Item(
                id=uid,
                width=float(box["length_mm"]),   # X-axis
                height=float(box["width_mm"]),    # Y-axis
                depth=float(box["height_mm"]),    # Z-axis (vertical)
                weight=float(box.get("weight_kg", 1.0)),
                allowed_rotations=list(allowed_rotations),
            )
            setattr(item, "fragile", bool(box.get("fragile", False)))
            setattr(item, "stackable", stackable)
            setattr(item, "strict_upright", strict_upright)
            meta = {
                "sku_id": box["sku_id"],
                "instance_index": instance_idx,
                "orig_box": box,
            }
            if stackable:
                stackable_items.append((item, meta))
            else:
                nonstackable_items.append((item, meta))
            uid += 1

    # Stackable first, non-stackable last
    ordered = stackable_items + nonstackable_items

    items: List[Item] = []
    item_meta: Dict[int, Dict[str, Any]] = {}
    for item, meta in ordered:
        items.append(item)
        item_meta[item.id] = meta

    n_ns = len(nonstackable_items)
    if n_ns:
        logger.info(f"{n_ns} non-stackable items moved to end of packing order")

    return items, item_meta


# ---------------------------------------------------------------------------
# Format conversion: GENPACK Placement → hackathon output
# ---------------------------------------------------------------------------

def _placement_to_hackathon(
    placement: Placement,
    item_meta: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    """Convert a single Placement to hackathon output format."""
    meta = item_meta[placement.item_id]
    rotation_code = ROTATION_CODE_MAP.get(placement.rotation, "LWH")

    return {
        "sku_id": meta["sku_id"],
        "instance_index": meta["instance_index"],
        "position": {
            "x_mm": int(round(placement.x)),
            "y_mm": int(round(placement.y)),
            "z_mm": int(round(placement.z)),
        },
        "dimensions_placed": {
            "length_mm": int(round(placement.w)),  # X extent
            "width_mm":  int(round(placement.h)),  # Y extent
            "height_mm": int(round(placement.d)),  # Z extent
        },
        "rotation_code": rotation_code,
    }


# ---------------------------------------------------------------------------
# Hackathon constraint filter (safety net — re-validates exact validator rules)
# ---------------------------------------------------------------------------

def _apply_hackathon_constraints(
    placements: List[Placement],
    container: Container,
    item_meta: Dict[int, Dict[str, Any]],
    support_threshold: float = HACKATHON_SUPPORT_THRESHOLD,
    tol: float = 1e-6,
) -> Tuple[List[Placement], List[int]]:
    """
    Re-validate placements against the exact rules in hackathon/validator.py.
    Also enforces the stackable=False constraint (nothing placed on top of non-stackable items).

    Checks (in order):
      1. Bounds: all coordinates within container
      2. No 3-D collisions
      3. Support ≥ threshold for items above z=0
      4. stackable=False: remove items placed on top of non-stackable items
      5. Weight limit

    Returns (kept_placements, removed_item_ids).
    """
    removed: List[int] = []

    # 1. Bounds
    bounds_ok: List[Placement] = []
    for p in placements:
        if (
            p.x >= -tol and p.x + p.w <= container.width + tol
            and p.y >= -tol and p.y + p.h <= container.height + tol
            and p.z >= -tol and p.z + p.d <= container.depth + tol
        ):
            bounds_ok.append(p)
        else:
            removed.append(p.item_id)
            logger.warning(f"HK-filter: item {p.item_id} out of bounds — removed")

    # 2. Collisions (keep first occurrence)
    no_collision: List[Placement] = []
    for p in bounds_ok:
        collides = False
        for o in no_collision:
            ox = max(0.0, min(p.x + p.w, o.x + o.w) - max(p.x, o.x))
            oy = max(0.0, min(p.y + p.h, o.y + o.h) - max(p.y, o.y))
            oz = max(0.0, min(p.z + p.d, o.z + o.d) - max(p.z, o.z))
            if ox > tol and oy > tol and oz > tol:
                collides = True
                break
        if collides:
            removed.append(p.item_id)
            logger.warning(f"HK-filter: item {p.item_id} collides — removed")
        else:
            no_collision.append(p)

    # 3. Support ≥ threshold
    support_ok: List[Placement] = []
    for p in no_collision:
        if p.z < tol:
            support_ok.append(p)
            continue
        base_area = p.w * p.h
        if base_area < tol:
            support_ok.append(p)
            continue
        supported = 0.0
        for o in no_collision:
            if o.item_id == p.item_id:
                continue
            if abs(o.z + o.d - p.z) < tol:
                ix = max(0.0, min(p.x + p.w, o.x + o.w) - max(p.x, o.x))
                iy = max(0.0, min(p.y + p.h, o.y + o.h) - max(p.y, o.y))
                supported += ix * iy
        ratio = supported / base_area
        if ratio >= support_threshold - tol:
            support_ok.append(p)
        else:
            removed.append(p.item_id)
            logger.warning(
                f"HK-filter: item {p.item_id} support {ratio:.3f} < {support_threshold} — removed"
            )

    # 4. stackable=False — remove items placed directly on top of non-stackable items.
    # Because we sorted non-stackable items last, they should already be at the top.
    # This pass is a safety net for edge cases.
    non_stackable_placed: Dict[int, Placement] = {
        p.item_id: p
        for p in support_ok
        if not item_meta[p.item_id]["orig_box"].get("stackable", True)
    }

    if non_stackable_placed:
        stackable_ok: List[Placement] = []
        for p in support_ok:
            violated = False
            meta = item_meta[p.item_id]
            if meta["orig_box"].get("stackable", True):
                # Is this item directly on top of a non-stackable one?
                for ns_id, ns_p in non_stackable_placed.items():
                    if abs(p.z - (ns_p.z + ns_p.d)) < tol:
                        ix = max(0.0, min(p.x + p.w, ns_p.x + ns_p.w) - max(p.x, ns_p.x))
                        iy = max(0.0, min(p.y + p.h, ns_p.y + ns_p.h) - max(p.y, ns_p.y))
                        if ix > tol and iy > tol:
                            violated = True
                            break
            if violated:
                removed.append(p.item_id)
                logger.warning(
                    f"HK-filter: item {p.item_id} placed on non-stackable {ns_id} — removed"
                )
            else:
                stackable_ok.append(p)
    else:
        stackable_ok = support_ok

    # Removing items due to stackable violations can make higher items lose support,
    # so run one more support pass on the reduced set.
    restacked_support_ok: List[Placement] = []
    for p in stackable_ok:
        if p.z < tol:
            restacked_support_ok.append(p)
            continue
        base_area = p.w * p.h
        if base_area < tol:
            restacked_support_ok.append(p)
            continue
        supported = 0.0
        for o in stackable_ok:
            if o.item_id == p.item_id:
                continue
            if abs(o.z + o.d - p.z) < tol:
                ix = max(0.0, min(p.x + p.w, o.x + o.w) - max(p.x, o.x))
                iy = max(0.0, min(p.y + p.h, o.y + o.h) - max(p.y, o.y))
                supported += ix * iy
        ratio = supported / base_area
        if ratio >= support_threshold - tol:
            restacked_support_ok.append(p)
        else:
            removed.append(p.item_id)
            logger.warning(
                f"HK-filter: item {p.item_id} lost support after stackable cleanup — removed"
            )

    # 5. Weight limit
    weight_ok: List[Placement] = []
    total_w = 0.0
    for p in restacked_support_ok:
        if total_w + p.weight <= container.max_weight + tol:
            weight_ok.append(p)
            total_w += p.weight
        else:
            removed.append(p.item_id)
            logger.warning(f"HK-filter: item {p.item_id} would exceed weight limit — removed")

    if removed:
        logger.info(f"HK-filter removed {len(removed)} item(s); {len(weight_ok)} remain")

    return weight_ok, removed


# ---------------------------------------------------------------------------
# Reason inference for unplaced items
# ---------------------------------------------------------------------------

def _reason_for_unplaced(
    box: Dict[str, Any],
    container: Container,
    total_weight_placed: float,
) -> str:
    if total_weight_placed + box.get("weight_kg", 0) > container.max_weight:
        return "weight_limit_exceeded"
    L, W, H = box["length_mm"], box["width_mm"], box["height_mm"]
    dims_sorted = sorted([L, W, H])
    bin_sorted = sorted([container.width, container.height, container.depth])
    if (dims_sorted[0] > bin_sorted[0]
            or dims_sorted[1] > bin_sorted[1]
            or dims_sorted[2] > bin_sorted[2]):
        return "height_limit_exceeded"
    return "no_space"


def _stackable_violation_count(
    placements: List[Placement],
    item_meta: Dict[int, Dict[str, Any]],
    tol: float = 1e-6,
) -> int:
    violations = 0
    for top in placements:
        for bottom in placements:
            if top.item_id == bottom.item_id:
                continue
            if abs(top.z - (bottom.z + bottom.d)) >= tol:
                continue
            ix = max(0.0, min(top.x + top.w, bottom.x + bottom.w) - max(top.x, bottom.x))
            iy = max(0.0, min(top.y + top.h, bottom.y + bottom.h) - max(top.y, bottom.y))
            if ix <= tol or iy <= tol:
                continue
            if not item_meta[bottom.item_id]["orig_box"].get("stackable", True):
                violations += 1
    return violations


def _compute_internal_scores(
    request: Dict[str, Any],
    response: Dict[str, Any],
    item_meta: Dict[int, Dict[str, Any]],
) -> Dict[str, float]:
    pallet = request["pallet"]
    pallet_vol = pallet["length_mm"] * pallet["width_mm"] * pallet["max_height_mm"]
    total_requested_items = sum(b["quantity"] for b in request["boxes"])

    placements = response.get("placements", [])
    placed_vol = sum(
        p["dimensions_placed"]["length_mm"]
        * p["dimensions_placed"]["width_mm"]
        * p["dimensions_placed"]["height_mm"]
        for p in placements
    )
    vol_util = placed_vol / pallet_vol if pallet_vol > 0 else 0.0
    item_coverage = len(placements) / total_requested_items if total_requested_items > 0 else 0.0

    boxes_meta = {b["sku_id"]: b for b in request["boxes"]}
    fragility_violations = 0
    placement_boxes = []
    for p in placements:
        sku = boxes_meta[p["sku_id"]]
        dim = p["dimensions_placed"]
        pos = p["position"]
        placement_boxes.append({
            "weight": sku["weight_kg"],
            "fragile": sku["fragile"],
            "stackable": sku.get("stackable", True),
            "x_min": pos["x_mm"],
            "x_max": pos["x_mm"] + dim["length_mm"],
            "y_min": pos["y_mm"],
            "y_max": pos["y_mm"] + dim["width_mm"],
            "z_min": pos["z_mm"],
            "z_max": pos["z_mm"] + dim["height_mm"],
        })

    for top in placement_boxes:
        if top["weight"] <= 2.0:
            continue
        for bottom in placement_boxes:
            if abs(top["z_min"] - bottom["z_max"]) >= 1e-6:
                continue
            ix = max(0, min(top["x_max"], bottom["x_max"]) - max(top["x_min"], bottom["x_min"]))
            iy = max(0, min(top["y_max"], bottom["y_max"]) - max(top["y_min"], bottom["y_min"]))
            if ix <= 0 or iy <= 0:
                continue
            if bottom["fragile"]:
                fragility_violations += 1

    fragility_score = max(0.0, 1.0 - 0.05 * fragility_violations)

    # Rebuild ids only for stackable counting
    remapped = []
    for idx, p in enumerate(response.get("placements", [])):
        dim = p["dimensions_placed"]
        pos = p["position"]
        meta_item_id = next(
            iid for iid, meta in item_meta.items()
            if meta["sku_id"] == p["sku_id"] and meta["instance_index"] == p["instance_index"]
        )
        remapped.append(
            Placement(
                item_id=meta_item_id,
                x=pos["x_mm"],
                y=pos["y_mm"],
                z=pos["z_mm"],
                w=dim["length_mm"],
                h=dim["width_mm"],
                d=dim["height_mm"],
                rotation=0,
                weight=boxes_meta[p["sku_id"]]["weight_kg"],
            )
        )
    stackable_violations = _stackable_violation_count(remapped, item_meta)
    stackable_score = max(0.0, 1.0 - 0.10 * stackable_violations)
    # Stackability is enforced in feasibility checks; this score is only
    # diagnostic and does not change the hackathon-equivalent final score.

    time_ms = response.get("solve_time_ms", 999999)
    if time_ms <= 1000:
        time_score = 1.0
    elif time_ms <= 5000:
        time_score = 0.7
    elif time_ms <= 30000:
        time_score = 0.3
    else:
        time_score = 0.0

    final_score = 0.50 * vol_util + 0.30 * item_coverage + 0.10 * fragility_score + 0.10 * time_score
    return {
        "volume_utilization": vol_util,
        "item_coverage": item_coverage,
        "fragility_score": fragility_score,
        "stackable_score": stackable_score,
        "time_score": time_score,
        "final_score": final_score,
    }


def _candidate_positions(limit: float, item_extent: float, existing_starts: List[float], existing_ends: List[float], grid_size: int) -> List[float]:
    vals = {0.0, max(0.0, limit - item_extent)}
    vals.update(v for v in existing_starts if 0.0 <= v <= limit - item_extent)
    vals.update(v for v in existing_ends if 0.0 <= v <= limit - item_extent)
    if grid_size > 0 and limit - item_extent > 0:
        for i in range(grid_size + 1):
            vals.add(i * (limit - item_extent) / grid_size)
    return sorted(vals)


def _can_place_candidate(
    candidate: Placement,
    placements: List[Placement],
    container: Container,
    item_meta: Dict[int, Dict[str, Any]],
    tol: float = 1e-6,
) -> bool:
    if not (
        candidate.x >= -tol and candidate.x + candidate.w <= container.width + tol
        and candidate.y >= -tol and candidate.y + candidate.h <= container.height + tol
        and candidate.z >= -tol and candidate.z + candidate.d <= container.depth + tol
    ):
        return False

    for o in placements:
        ox = max(0.0, min(candidate.x + candidate.w, o.x + o.w) - max(candidate.x, o.x))
        oy = max(0.0, min(candidate.y + candidate.h, o.y + o.h) - max(candidate.y, o.y))
        oz = max(0.0, min(candidate.z + candidate.d, o.z + o.d) - max(candidate.z, o.z))
        if ox > tol and oy > tol and oz > tol:
            return False

    if candidate.z > tol:
        base_area = candidate.w * candidate.h
        supported = 0.0
        for o in placements:
            if abs(o.z + o.d - candidate.z) < tol:
                ix = max(0.0, min(candidate.x + candidate.w, o.x + o.w) - max(candidate.x, o.x))
                iy = max(0.0, min(candidate.y + candidate.h, o.y + o.h) - max(candidate.y, o.y))
                supported += ix * iy
        if base_area <= tol or supported / base_area < HACKATHON_SUPPORT_THRESHOLD - tol:
            return False

    cand_meta = item_meta[candidate.item_id]["orig_box"]
    for o in placements:
        ix = max(0.0, min(candidate.x + candidate.w, o.x + o.w) - max(candidate.x, o.x))
        iy = max(0.0, min(candidate.y + candidate.h, o.y + o.h) - max(candidate.y, o.y))
        if ix <= tol or iy <= tol:
            continue
        if abs(candidate.z - (o.z + o.d)) < tol and not item_meta[o.item_id]["orig_box"].get("stackable", True):
            return False
        if abs(o.z - (candidate.z + candidate.d)) < tol and not cand_meta.get("stackable", True):
            return False
        # Keep fragility score perfect when possible: do not place heavy items on fragile ones.
        if abs(candidate.z - (o.z + o.d)) < tol and o.weight <= 2.0:
            pass
        elif abs(candidate.z - (o.z + o.d)) < tol and item_meta[o.item_id]["orig_box"].get("fragile", False) and candidate.weight > 2.0:
            return False
        if abs(o.z - (candidate.z + candidate.d)) < tol and cand_meta.get("fragile", False) and o.weight > 2.0:
            return False

    return True


_ROTATION_PERMUTATIONS: List[Tuple[int, int, int]] = [
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
]


def _apply_rotation_dims(w: float, h: float, d: float, rot: int) -> Tuple[float, float, float]:
    if rot < 0 or rot >= len(_ROTATION_PERMUTATIONS):
        return w, h, d
    a, b, c = _ROTATION_PERMUTATIONS[rot]
    dims = (w, h, d)
    return dims[a], dims[b], dims[c]


def _recover_missing_items(
    placements: List[Placement],
    items_by_id: Dict[int, Item],
    missing_ids: List[int],
    container: Container,
    item_meta: Dict[int, Dict[str, Any]],
    grid_size: int = 7,
    sort_mode: str = "hybrid",
) -> List[Placement]:
    """Try to greedily recover missing items under exact hard constraints."""
    result = list(placements)
    current_weight = sum(p.weight for p in result)

    def sort_key(item_id: int) -> tuple:
        meta = item_meta[item_id]["orig_box"]
        it = items_by_id[item_id]
        volume = it.width * it.height * it.depth
        if sort_mode == "coverage":
            return (
                volume,
                it.weight,
            )
        if sort_mode == "density":
            blended = (0.50 * volume / container.volume()) + (0.30 / max(1, len(items_by_id)))
            return (
                -(blended / max(volume, 1.0)),
                volume,
            )
        return (
            -volume,
            -it.weight,
        )

    def deferred_phase(item_id: int) -> bool:
        meta = item_meta[item_id]["orig_box"]
        return meta.get("fragile", False) or not meta.get("stackable", True)

    # Two-phase queue:
    # 1) regular items
    # 2) fragile or non-stackable items
    # Within each phase, keep the existing heuristic ordering.
    ordered_missing_ids = sorted(
        missing_ids,
        key=lambda item_id: (deferred_phase(item_id),) + sort_key(item_id),
    )

    for item_id in ordered_missing_ids:
        item = items_by_id[item_id]
        meta = item_meta[item_id]["orig_box"]
        if current_weight + item.weight > container.max_weight + 1e-9:
            continue

        z_candidates = sorted({0.0, *[p.z + p.d for p in result]})
        if meta.get("fragile", False) or not meta.get("stackable", True):
            z_candidates = list(reversed(z_candidates))

        candidate_groups: List[List[Placement]] = []
        for rot in item.allowed_rotations:
            if rot == 0:
                w, h, d = item.width, item.height, item.depth
            else:
                w, h, d = _apply_rotation_dims(item.width, item.height, item.depth, rot)

            x_starts = [p.x for p in result]
            x_ends = [p.x + p.w for p in result]
            y_starts = [p.y for p in result]
            y_ends = [p.y + p.h for p in result]
            xs = _candidate_positions(container.width, w, x_starts, x_ends, grid_size)
            ys = _candidate_positions(container.height, h, y_starts, y_ends, grid_size)

            rotation_candidates: List[Placement] = []
            for z in z_candidates:
                if z + d > container.depth + 1e-9:
                    continue
                for x in xs:
                    for y in ys:
                        candidate = Placement(
                            item_id=item_id,
                            x=x,
                            y=y,
                            z=z,
                            w=w,
                            h=h,
                            d=d,
                            rotation=rot,
                            weight=item.weight,
                        )
                        if _can_place_candidate(candidate, result, container, item_meta):
                            rotation_candidates.append(candidate)
            if rotation_candidates:
                candidate_groups.append(rotation_candidates)

        chosen_candidate = _select_candidate_with_transformer(candidate_groups, result, container)
        if chosen_candidate is not None:
            result.append(chosen_candidate)
            current_weight += item.weight
    return result


def _best_recovery_variant(
    placements: List[Placement],
    items_by_id: Dict[int, Item],
    missing_ids: List[int],
    container: Container,
    item_meta: Dict[int, Dict[str, Any]],
    total_requested_items: int,
    grid_size: int,
) -> List[Placement]:
    best = list(placements)
    best_metrics = _score_placements(best, container, item_meta, total_requested_items)
    grid_candidates = {grid_size}

    for candidate_grid in sorted(grid_candidates):
        for mode in RECOVERY_SORT_MODES:
            trial = _recover_missing_items(
                placements,
                items_by_id,
                missing_ids,
                container,
                item_meta,
                grid_size=candidate_grid,
                sort_mode=mode,
            )
            trial, _ = _apply_hackathon_constraints(trial, container, item_meta)
            metrics = _score_placements(trial, container, item_meta, total_requested_items)
            if metrics["proxy_score"] > best_metrics["proxy_score"] + 1e-6:
                best = trial
                best_metrics = metrics
    return best


def _score_placements(
    placements: List[Placement],
    container: Container,
    item_meta: Dict[int, Dict[str, Any]],
    total_requested_items: int,
) -> Dict[str, float]:
    placed_vol = sum(p.w * p.h * p.d for p in placements)
    vol_util = placed_vol / container.volume() if container.volume() > 0 else 0.0
    item_coverage = len(placements) / total_requested_items if total_requested_items > 0 else 0.0

    fragility_violations = 0
    for top in placements:
        if top.weight <= 2.0:
            continue
        for bottom in placements:
            if top.item_id == bottom.item_id:
                continue
            if abs(top.z - (bottom.z + bottom.d)) >= 1e-6:
                continue
            ix = max(0.0, min(top.x + top.w, bottom.x + bottom.w) - max(top.x, bottom.x))
            iy = max(0.0, min(top.y + top.h, bottom.y + bottom.h) - max(top.y, bottom.y))
            if ix <= 0 or iy <= 0:
                continue
            if item_meta[bottom.item_id]["orig_box"].get("fragile", False):
                fragility_violations += 1
    fragility_score = max(0.0, 1.0 - FRAGILITY_PENALTY_STEP * fragility_violations)

    stackable_score = max(0.0, 1.0 - 0.10 * _stackable_violation_count(placements, item_meta))
    # Internal proxy mirrors the main hackathon metrics (time excluded for search).
    proxy_score = (
        PROXY_WEIGHT_VOLUME * vol_util
        + PROXY_WEIGHT_COVERAGE * item_coverage
        + PROXY_WEIGHT_FRAGILITY * fragility_score
    )
    return {
        "volume_utilization": vol_util,
        "item_coverage": item_coverage,
        "fragility_score": fragility_score,
        "stackable_score": stackable_score,
        "proxy_score": proxy_score,
    }


def _improve_by_replacement(
    placements: List[Placement],
    items_by_id: Dict[int, Item],
    container: Container,
    item_meta: Dict[int, Dict[str, Any]],
    total_requested_items: int,
    max_rounds: int = REPLACEMENT_MAX_ROUNDS,
    candidate_limit: int = REPLACEMENT_CANDIDATE_LIMIT,
    pair_candidate_limit: int = REPLACEMENT_PAIR_CANDIDATE_LIMIT,
) -> List[Placement]:
    """
    Local search:
    remove a few likely blocker placements, then try to recover a better set of items.

    This is still hint-free: it only uses the current packed layout plus box parameters.
    """
    current = list(placements)
    current_score = _score_placements(current, container, item_meta, total_requested_items)["proxy_score"]

    for _ in range(max_rounds):
        placed_ids = {p.item_id for p in current}
        missing_ids = [iid for iid in items_by_id if iid not in placed_ids]
        if not missing_ids:
            break

        # Candidate blockers: high-up and relatively low-volume placements are good swap targets.
        ranked_candidates = sorted(
            current,
            key=lambda p: (
                -(p.z + p.d),
                p.w * p.h * p.d,
                p.weight,
            ),
        )[:candidate_limit]

        improved = False
        best_variant = current
        best_variant_score = current_score

        for blocker in ranked_candidates:
            reduced = [p for p in current if p.item_id != blocker.item_id]
            trial_missing = missing_ids + [blocker.item_id]
            recovered = _best_recovery_variant(
                reduced,
                items_by_id,
                trial_missing,
                container,
                item_meta,
                total_requested_items,
                grid_size=9,
            )
            metrics = _score_placements(recovered, container, item_meta, total_requested_items)
            if metrics["proxy_score"] > best_variant_score + 1e-6:
                best_variant = recovered
                best_variant_score = metrics["proxy_score"]
                improved = True

        # Try a small number of blocker pairs for harder cases.
        pair_candidates = ranked_candidates[:pair_candidate_limit]
        for i in range(len(pair_candidates)):
            for j in range(i + 1, len(pair_candidates)):
                remove_ids = {pair_candidates[i].item_id, pair_candidates[j].item_id}
                reduced = [p for p in current if p.item_id not in remove_ids]
                trial_missing = missing_ids + list(remove_ids)
                recovered = _best_recovery_variant(
                    reduced,
                    items_by_id,
                    trial_missing,
                    container,
                    item_meta,
                    total_requested_items,
                    grid_size=9,
                )
                metrics = _score_placements(recovered, container, item_meta, total_requested_items)
                if metrics["proxy_score"] > best_variant_score + 1e-6:
                    best_variant = recovered
                    best_variant_score = metrics["proxy_score"]
                    improved = True

        if improved:
            logger.info(
                f"Replacement pass improved proxy score {current_score:.4f} -> {best_variant_score:.4f}"
            )
            current = best_variant
            current_score = best_variant_score
        else:
            break

    return current


# ---------------------------------------------------------------------------
# Visualization helper
# ---------------------------------------------------------------------------

def _save_visualization(
    container: Container,
    placements: List[Placement],
    output_path: str,
    task_id: str,
    item_meta: Dict[int, Dict[str, Any]],
    score_info: Optional[Dict[str, Any]] = None,
) -> None:
    """Save interactive Plotly HTML + PNG visualization to output_path (without .html)."""
    try:
        sys.path.insert(0, _ROOT_DIR)
        from visualization.plot3d import visualize as _viz

        def _lerp_color(start: tuple[int, int, int], end: tuple[int, int, int], t: float) -> str:
            t = max(0.0, min(1.0, t))
            r = int(round(start[0] + (end[0] - start[0]) * t))
            g = int(round(start[1] + (end[1] - start[1]) * t))
            b = int(round(start[2] + (end[2] - start[2]) * t))
            return f"#{r:02X}{g:02X}{b:02X}"

        def _gradient_color(order: int, total: int) -> str:
            if total <= 1:
                return "#22C55E"
            t = (order - 1) / (total - 1)
            light_green = (220, 252, 231)
            dark_green = (21, 128, 61)
            return _lerp_color(light_green, dark_green, t)

        title = f"GOPT — {task_id}"
        if score_info and score_info.get("valid"):
            m = score_info.get("metrics", {})
            title += (
                f"  |  score={score_info.get('final_score', 0):.3f}"
                f"  vol={m.get('volume_utilization', 0):.2%}"
                f"  cov={m.get('item_coverage', 0):.2%}"
            )

        viz_metrics = None
        if score_info and score_info.get("valid"):
            metrics = dict(score_info.get("metrics", {}))
            metrics["final_score"] = float(score_info.get("final_score", 0.0))
            viz_metrics = metrics

        item_labels: Dict[int, str] = {}
        placement_orders: Dict[int, int] = {}
        order_color_map: Dict[int, str] = {}
        non_stackable_ids: Set[int] = set()
        fragile_ids: Set[int] = set()
        total_weight = 0.0
        ordered_placements = sorted(
            placements,
            key=lambda p: (
                float(p.z),
                float(p.x),
                float(p.y),
                str(item_meta[p.item_id]["sku_id"]),
                int(item_meta[p.item_id]["instance_index"]),
            ),
        )
        total_placed = len(ordered_placements)
        for order, p in enumerate(ordered_placements, start=1):
            placement_orders[p.item_id] = order
            order_color_map[p.item_id] = _gradient_color(order, total_placed)

        for p in placements:
            meta = item_meta[p.item_id]["orig_box"]
            placement_order = placement_orders[p.item_id]
            fragile = bool(meta.get("fragile", False))
            stackable = bool(meta.get("stackable", True))
            strict_upright = bool(meta.get("strict_upright", False))
            weight = float(meta.get("weight_kg", 0.0))
            total_weight += weight

            if not stackable:
                non_stackable_ids.add(p.item_id)
            if fragile:
                fragile_ids.add(p.item_id)

            tags = []
            if fragile:
                tags.append("fragile")
            if not stackable:
                tags.append("non-stackable")
            if strict_upright:
                tags.append("upright")
            tag_text = f" [{' | '.join(tags)}]" if tags else ""
            item_labels[p.item_id] = f"Item {p.item_id}{tag_text} | rot={p.rotation} | w={weight:.2f}kg"

        legend_lines = [
            "<b>Styles</b>",
            "Fill color: placement order gradient (early -> late)",
            "Black dotted edges: non-stackable items",
            "Dark red dashed edges: fragile items",
        ]

        _viz(
            container=container,
            placements=placements,
            kpi_scores=viz_metrics,
            output_path=output_path,
            title=title,
            save_png=True,
            color_map=order_color_map,
            item_labels=item_labels,
            legend_lines=legend_lines,
            non_stackable_ids=non_stackable_ids or None,
            fragile_ids=fragile_ids or None,
            placement_orders=placement_orders,
        )
    except Exception as e:
        logger.warning(f"Visualization failed: {e}")


# ---------------------------------------------------------------------------
# Main solve function
# ---------------------------------------------------------------------------

def solve(
    request: Dict[str, Any],
    output_dir: str = "output",
    fast: bool = False,
) -> Tuple[Dict[str, Any], List[Placement], Container, Dict[int, Dict[str, Any]]]:
    """
    Solve a hackathon-format packing request.

    Args:
        request:      Hackathon input dict.
        profile:      GENPACK config profile ('paper' or 'hackathon').
        output_dir:   Directory for pipeline artefacts.
        extra_config: Optional config field overrides.
        fast:         If True, use speed-optimised GA (fewer pop/gen).
                      Default is False — prioritise quality (vol_util, coverage).

    Returns:
        (response_dict, valid_placements, container, item_meta)
    """
    t_start = time.perf_counter()

    pallet = request["pallet"]
    boxes = request["boxes"]
    task_id = request.get("task_id", "unknown")

    logger.info(
        f"Task: {task_id}  |  pallet "
        f"{pallet['length_mm']}×{pallet['width_mm']}×{pallet['max_height_mm']}  "
        f"|  {len(boxes)} SKUs"
    )

    # Build internal types — non-stackable items go last
    container = _build_container(pallet)
    items, item_meta = _build_items(boxes)
    items_by_id = {it.id: it for it in items}
    total_items = len(items)
    logger.info(f"Expanded to {total_items} item instances")

    # Self-contained greedy packing: start from empty layout and try to place
    # every item under exact hackathon feasibility rules.
    os.makedirs(output_dir, exist_ok=True)

    base_grid = 5 if fast else 9
    initial_missing = [it.id for it in items]
    valid_placements: List[Placement] = _recover_missing_items(
        [],
        items_by_id,
        initial_missing,
        container,
        item_meta,
        grid_size=base_grid,
        sort_mode="hybrid",
    )

    # Apply hackathon constraints (support ≥ 60%, stackable, bounds, weight)
    valid_placements, hk_removed = _apply_hackathon_constraints(
        valid_placements, container, item_meta
    )
    if hk_removed:
        logger.warning(f"Hackathon filter removed {len(hk_removed)} placement(s)")

    # Try to recover any items still missing after the final hard-constraint filter.
    missing_ids = [it.id for it in items if it.id not in {p.item_id for p in valid_placements}]
    if missing_ids:
        recovered = _best_recovery_variant(
            valid_placements,
            items_by_id,
            missing_ids,
            container,
            item_meta,
            total_items,
            grid_size=max(7, base_grid),
        )
        if len(recovered) > len(valid_placements):
            logger.info(
                f"Recovery pass placed {len(recovered) - len(valid_placements)} additional item(s)"
            )
            valid_placements = recovered

    # Local replacement search: swap out likely blocker placements if that lets us
    # recover a better set of items.
    improved = _improve_by_replacement(
        valid_placements,
        items_by_id,
        container,
        item_meta,
        total_items,
    )
    if len(improved) != len(valid_placements) or {p.item_id for p in improved} != {p.item_id for p in valid_placements}:
        valid_placements = improved
        logger.info(f"Replacement search kept {len(valid_placements)} final placements")

    # Build output placements
    placed_ids: Set[int] = {p.item_id for p in valid_placements}
    total_weight_placed = sum(
        item_meta[p.item_id]["orig_box"].get("weight_kg", 0.0)
        for p in valid_placements
    )

    out_placements = [_placement_to_hackathon(p, item_meta) for p in valid_placements]

    # Build unplaced list (grouped by SKU)
    unplaced_by_sku: Dict[str, int] = {}
    for iid, meta in item_meta.items():
        if iid not in placed_ids:
            sku = meta["sku_id"]
            unplaced_by_sku[sku] = unplaced_by_sku.get(sku, 0) + 1

    out_unplaced = []
    for sku_id, qty in unplaced_by_sku.items():
        box_spec = next((b for b in boxes if b["sku_id"] == sku_id), {})
        reason = _reason_for_unplaced(box_spec, container, total_weight_placed)
        out_unplaced.append({
            "sku_id": sku_id,
            "quantity_unplaced": qty,
            "reason": reason,
        })

    solve_time_ms = int(round((time.perf_counter() - t_start) * 1000))
    logger.info(
        f"Done in {solve_time_ms} ms  |  placed {len(valid_placements)}/{total_items}  "
        f"|  unplaced SKUs: {len(out_unplaced)}"
    )

    response = {
        "task_id": task_id,
        "solver_version": SOLVER_VERSION,
        "solve_time_ms": solve_time_ms,
        "placements": out_placements,
        "unplaced": out_unplaced,
    }

    score_log = _compute_internal_scores(request, response, item_meta)
    logger.info(
        "Soft scores: "
        f"vol={score_log['volume_utilization']:.4f} "
        f"coverage={score_log['item_coverage']:.4f} "
        f"fragility={score_log['fragility_score']:.4f} "
        f"stackable={score_log['stackable_score']:.4f} "
        f"time={score_log['time_score']:.4f} "
        f"est_final={score_log['final_score']:.4f}"
    )

    return response, valid_placements, container, item_meta


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="GENPACK hackathon solver — reads request JSON, writes response JSON + visualization"
    )
    parser.add_argument("--input", "-i", required=True, help="Hackathon request JSON")
    parser.add_argument(
        "--out-dir", "-o", default=None,
        help=(
            "Output directory for response JSON and visualization. "
            "Defaults to a sub-folder next to the input file named 'results/<task_id>'"
        ),
    )
    parser.add_argument(
        "--validate", "-v", action="store_true",
        help="Validate with hackathon/validator.py and print score",
    )
    parser.add_argument(
        "--fast", action="store_true", default=False,
        help="Use speed-optimised GA parameters (< 5 s, lower quality)",
    )
    parser.add_argument(
        "--no-fast", dest="fast", action="store_false",
        help="(default) Use quality-optimised GA — prioritise vol_util and coverage",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override random seed (kept for CLI compatibility, no effect)")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        request = json.load(f)

    task_id = request.get("task_id", "unknown")

    # Determine output directory
    if args.out_dir:
        out_dir = args.out_dir
    else:
        input_dir = os.path.dirname(os.path.abspath(args.input))
        out_dir = os.path.join(input_dir, "results", task_id)
    os.makedirs(out_dir, exist_ok=True)

    # Solve
    response, valid_placements, container, item_meta = solve(
        request,
        output_dir=os.path.join(out_dir, "pipeline"),
        fast=args.fast,
    )

    # Save response JSON
    response_path = os.path.join(out_dir, f"response_{task_id}.json")
    with open(response_path, "w", encoding="utf-8") as f:
        json.dump(response, f, indent=2, ensure_ascii=False)
    logger.info(f"Response saved: {response_path}")

    # Validate
    score_info: Optional[Dict[str, Any]] = None
    if args.validate:
        try:
            sys.path.insert(0, _SCRIPT_DIR)
            from validator import evaluate_solution
            score_info = evaluate_solution(request, response)

            print("\n" + "=" * 55)
            print("  HACKATHON VALIDATOR RESULT")
            print("=" * 55)
            if score_info.get("valid"):
                m = score_info.get("metrics", {})
                stackable_score = _compute_internal_scores(request, response, item_meta)["stackable_score"]
                print(f"  Status          : VALID")
                print(f"  Volume util     : {m.get('volume_utilization', 0):.4f}")
                print(f"  Item coverage   : {m.get('item_coverage', 0):.4f}")
                print(f"  Fragility score : {m.get('fragility_score', 0):.4f}")
                print(f"  Stackable score : {stackable_score:.4f}")
                print(f"  Time score      : {m.get('time_score', 0):.4f}")
                print(f"  FINAL SCORE     : {score_info.get('final_score', 0):.4f}")
            else:
                print(f"  Status : INVALID")
                print(f"  Error  : {score_info.get('error', 'unknown')}")
            print("=" * 55 + "\n")
        except Exception as e:
            logger.error(f"Validation failed: {e}")
            import traceback
            traceback.print_exc()

    # Save visualization
    viz_path = os.path.join(out_dir, f"viz_{task_id}.html")
    _save_visualization(container, valid_placements, viz_path, task_id, item_meta, score_info)
    logger.info(f"Visualization saved: {viz_path}")


if __name__ == "__main__":
    main()
