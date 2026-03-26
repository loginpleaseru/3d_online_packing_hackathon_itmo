"""
Geometry utilities: rotation enumeration, AABB overlap, support-area computation.
All operations are numpy-based; torch variants are in ga/fitness.py.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Tuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from core.placement import Placement

# ---------------------------------------------------------------------------
# Rotation definitions
# All 6 axis-aligned orientations of a box (w, h, d):
#   rotation index → (width_axis, height_axis, depth_axis) permutation of (W,H,D)
# We label them 0-5 and each maps original (W, H, D) to placed (w, h, d).
# ---------------------------------------------------------------------------
_ROTATION_PERMUTATIONS: List[Tuple[int, int, int]] = [
    (0, 1, 2),  # 0: original         W H D
    (0, 2, 1),  # 1: rotate around X  W D H
    (1, 0, 2),  # 2: rotate around Z  H W D
    (1, 2, 0),  # 3: HxDxW            H D W
    (2, 0, 1),  # 4: DxWxH            D W H
    (2, 1, 0),  # 5: DxHxW            D H W
]

ROTATION_NAMES = [
    "WxHxD (original)",
    "WxDxH (X-flip H/D)",
    "HxWxD (Z-rot 90°)",
    "HxDxW (Z-rot 90°+X-flip)",
    "DxWxH (Y-rot 90°)",
    "DxHxW (Y-rot 90°+X-flip)",
]


def apply_rotation(W: float, H: float, D: float, rot: int) -> Tuple[float, float, float]:
    """Return (w, h, d) after applying rotation index `rot` to original dims (W, H, D)."""
    dims = (W, H, D)
    perm = _ROTATION_PERMUTATIONS[rot]
    return dims[perm[0]], dims[perm[1]], dims[perm[2]]


def get_rotations(
    W: float, H: float, D: float, allowed_rotations: List[int]
) -> List[Tuple[int, float, float, float]]:
    """
    Return list of (rotation_index, w, h, d) for all allowed rotations.
    Deduplicates identical resulting dimensions.
    """
    seen = set()
    results = []
    for rot in allowed_rotations:
        w, h, d = apply_rotation(W, H, D, rot)
        key = (round(w, 6), round(h, 6), round(d, 6))
        if key not in seen:
            seen.add(key)
            results.append((rot, w, h, d))
    return results


# ---------------------------------------------------------------------------
# FreeBox
# ---------------------------------------------------------------------------
@dataclass
class FreeBox:
    """Axis-aligned free space rectangle in 3D."""
    x: float
    y: float
    z: float
    w: float  # along X
    h: float  # along Y (height in 2D MaxRects, depth in 3D)
    d: float  # along Z (vertical)

    def volume(self) -> float:
        return self.w * self.h * self.d

    def can_fit(self, iw: float, ih: float, id_: float) -> bool:
        return iw <= self.w + 1e-9 and ih <= self.h + 1e-9 and id_ <= self.d + 1e-9

    @property
    def x2(self) -> float: return self.x + self.w
    @property
    def y2(self) -> float: return self.y + self.h
    @property
    def z2(self) -> float: return self.z + self.d


# ---------------------------------------------------------------------------
# AABB Collision Detection
# ---------------------------------------------------------------------------
def aabb_overlap(
    ax: float, ay: float, az: float, aw: float, ah: float, ad: float,
    bx: float, by: float, bz: float, bw: float, bh: float, bd: float,
    tol: float = 1e-6,
) -> bool:
    """Return True if two axis-aligned boxes overlap (strict, tolerance-aware)."""
    if ax + aw <= bx + tol: return False
    if bx + bw <= ax + tol: return False
    if ay + ah <= by + tol: return False
    if by + bh <= ay + tol: return False
    if az + ad <= bz + tol: return False
    if bz + bd <= az + tol: return False
    return True


def placements_overlap(p1: "Placement", p2: "Placement", tol: float = 1e-6) -> bool:
    """Check if two Placement objects overlap."""
    return aabb_overlap(
        p1.x, p1.y, p1.z, p1.w, p1.h, p1.d,
        p2.x, p2.y, p2.z, p2.w, p2.h, p2.d,
        tol=tol,
    )


def any_overlap(placements: List["Placement"], tol: float = 1e-6) -> bool:
    """O(n²) check if any pair of placements overlap."""
    for i in range(len(placements)):
        for j in range(i + 1, len(placements)):
            if placements_overlap(placements[i], placements[j], tol):
                return True
    return False


# ---------------------------------------------------------------------------
# Support Area Computation
# ---------------------------------------------------------------------------
def compute_support_area(
    p: "Placement", others: List["Placement"], tol: float = 1e-6
) -> float:
    """
    Compute the fraction of p's base area that is supported by items below it.
    An item supports p if its top face touches p's bottom face (within tol)
    and their footprints overlap.
    Returns float in [0, 1].
    """
    base_area = p.w * p.h
    if base_area < 1e-12:
        return 1.0  # degenerate

    supported = 0.0
    for o in others:
        if o.item_id == p.item_id:
            continue
        # o's top must touch p's bottom
        if abs(o.z + o.d - p.z) > tol:
            continue
        # compute XY intersection
        ix = max(0.0, min(p.x + p.w, o.x + o.w) - max(p.x, o.x))
        iy = max(0.0, min(p.y + p.h, o.y + o.h) - max(p.y, o.y))
        supported += ix * iy

    return min(1.0, supported / base_area)


def compute_side_support_fraction(
    p: "Placement", others: List["Placement"], container_w: float, container_h: float,
    contact_threshold: float = 0.20, tol: float = 1e-6,
) -> float:
    """
    Compute fraction of the 4 vertical faces of p that have >contact_threshold contact
    with a neighbour or with a container wall.
    Returns float in [0, 1] (0=no sides supported, 1=all 4 sides).
    """
    # face areas (XZ, YZ planes)
    faces = [
        ("left",   p.x,         p.y,         p.h, p.d),   # x-min face: area h*d
        ("right",  p.x + p.w,   p.y,         p.h, p.d),   # x-max face
        ("front",  p.x,         p.y,         p.w, p.d),   # y-min face: area w*d
        ("back",   p.x,         p.y + p.h,   p.w, p.d),   # y-max face
    ]
    # Wall contacts
    wall_contact = [
        abs(p.x - 0) < tol,
        abs(p.x + p.w - container_w) < tol,
        abs(p.y - 0) < tol,
        abs(p.y + p.h - container_h) < tol,
    ]
    supported_count = sum(1 for w in wall_contact if w)

    for o in others:
        if o.item_id == p.item_id:
            continue
        # Must share vertical extent
        z_lo = max(p.z, o.z)
        z_hi = min(p.z + p.d, o.z + o.d)
        if z_hi - z_lo < tol:
            continue
        z_contact = z_hi - z_lo

        # x-min face (left): o's right face at p's left
        if abs(o.x + o.w - p.x) < tol:
            y_lo = max(p.y, o.y); y_hi = min(p.y + p.h, o.y + o.h)
            contact = max(0.0, y_hi - y_lo) * z_contact
            face_area = p.h * p.d
            if face_area > 0 and contact / face_area >= contact_threshold:
                wall_contact[0] = True
        # x-max face (right): o's left face at p's right
        if abs(o.x - (p.x + p.w)) < tol:
            y_lo = max(p.y, o.y); y_hi = min(p.y + p.h, o.y + o.h)
            contact = max(0.0, y_hi - y_lo) * z_contact
            face_area = p.h * p.d
            if face_area > 0 and contact / face_area >= contact_threshold:
                wall_contact[1] = True
        # y-min face (front): o's back face at p's front
        if abs(o.y + o.h - p.y) < tol:
            x_lo = max(p.x, o.x); x_hi = min(p.x + p.w, o.x + o.w)
            contact = max(0.0, x_hi - x_lo) * z_contact
            face_area = p.w * p.d
            if face_area > 0 and contact / face_area >= contact_threshold:
                wall_contact[2] = True
        # y-max face (back): o's front face at p's back
        if abs(o.y - (p.y + p.h)) < tol:
            x_lo = max(p.x, o.x); x_hi = min(p.x + p.w, o.x + o.w)
            contact = max(0.0, x_hi - x_lo) * z_contact
            face_area = p.w * p.d
            if face_area > 0 and contact / face_area >= contact_threshold:
                wall_contact[3] = True

    return sum(1 for w in wall_contact if w) / 4.0


# ---------------------------------------------------------------------------
# Bounding-box helpers
# ---------------------------------------------------------------------------
def compute_centroid_xy(placements: List["Placement"]) -> Tuple[float, float]:
    """Mass-weighted centroid of list of placements."""
    total_w = sum(p.weight for p in placements)
    if total_w < 1e-12:
        cx = np.mean([p.x + p.w / 2 for p in placements]) if placements else 0.0
        cy = np.mean([p.y + p.h / 2 for p in placements]) if placements else 0.0
        return float(cx), float(cy)
    cx = sum((p.x + p.w / 2) * p.weight for p in placements) / total_w
    cy = sum((p.y + p.h / 2) * p.weight for p in placements) / total_w
    return cx, cy


def max_height(placements: List["Placement"]) -> float:
    """Maximum top-Z across all placements (H* in the paper)."""
    if not placements:
        return 0.0
    return max(p.z + p.d for p in placements)
