"""
offline_search.py

Beam search engine for offline 3D bin packing using a pretrained PCT model.

The search loop implements the following offline decision process:
  - State: PackingOfflineDiscrete env snapshot + metadata
  - At each step: rank remaining items → for each top-K item → score leaf nodes
                 → keep top-M placements → expand beam states
  - Rank beam by packed_volume_ratio + alpha * prior_score

No training required: this wraps the pretrained online PCT placement policy
directly for offline item-order search.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Any
import copy
import numpy as np


# ---------------------------------------------------------------------------
# Beam state
# ---------------------------------------------------------------------------

@dataclass
class BeamState:
    """Represents one candidate packing solution in the beam."""
    env: Any                          # PackingOfflineDiscrete snapshot
    packed_ratio: float               # Current space utilization [0, 1]
    packed_count: int                 # Number of items packed so far
    prior_score: float = 0.0         # Cumulative log-probability from model
    history: List = field(default_factory=list)  # List of (item_idx, leaf_idx) actions


# ---------------------------------------------------------------------------
# Item selection heuristic
# ---------------------------------------------------------------------------

def rank_items_by_heuristic(remaining_items, topk, env=None):
    """
    Rank remaining items by a cheap heuristic for beam search pruning.

    Strategy: volume-descending (large items first).
    Also pre-filters items with no feasible placement at all.

    Args:
        remaining_items: list of [x,y,z] items
        topk:            maximum number of items to return
        env:             PackingOfflineDiscrete (used for feasibility pre-check)

    Returns:
        List of (original_index, item) pairs, up to topk elements
    """
    scored = []
    for idx, item in enumerate(remaining_items):
        # Pre-filter: skip items with zero feasible placements (saves expand time)
        if env is not None:
            leafs = env.get_feasible_leaf_nodes_for_item(item)
            if not np.any(leafs[:, -1] > 0):
                continue
        vol = item[0] * item[1] * item[2]
        scored.append((idx, item, vol))

    # Sort descending by volume
    scored.sort(key=lambda x: x[2], reverse=True)
    return [(s[0], s[1]) for s in scored[:topk]]


# ---------------------------------------------------------------------------
# State expansion
# ---------------------------------------------------------------------------

def expand_state(state, model, args, device):
    """
    Expand a beam state by trying top-K items × top-M placements.

    Args:
        state:  BeamState to expand
        model:  DRL_GAT (eval mode)
        args:   namespace with topk_items, topk_leaves, etc.
        device: torch device

    Returns:
        List of BeamState children (may be empty if no feasible moves)
    """
    from offline_policy_adapter import score_placement

    if state.env.done():
        return []

    remaining = state.env.get_remaining_items()
    if len(remaining) == 0:
        return []

    # Select candidate items
    candidate_items = rank_items_by_heuristic(remaining, args.topk_items, env=state.env)

    children = []
    for item_idx, item in candidate_items:
        # Score placements using pretrained PCT model
        probs, leaf_node_vec, value = score_placement(model, state.env, item, args, device)

        # Find valid leaf positions (last column = 1 means feasible)
        valid_ids = np.where(leaf_node_vec[:, -1] > 0)[0]
        if len(valid_ids) == 0:
            continue

        # Score valid positions and take top-M
        valid_scored = [(i, float(probs[i])) for i in valid_ids if i < len(probs)]
        valid_scored.sort(key=lambda x: x[1], reverse=True)
        top_leaves = valid_scored[:args.topk_leaves]

        for leaf_idx, prob in top_leaves:
            child_env = state.env.clone()
            leaf_node = leaf_node_vec[leaf_idx].copy()

            success = child_env.place_item_by_index(item_idx, leaf_node)
            if not success:
                continue

            log_p_increment = float(np.log(max(prob, 1e-12)))
            child = BeamState(
                env=child_env,
                packed_ratio=child_env.get_packed_ratio(),
                packed_count=child_env.get_packed_count(),
                prior_score=state.prior_score + log_p_increment,
                history=state.history + [(item_idx, leaf_idx, list(item))]
            )
            children.append(child)

    return children


# ---------------------------------------------------------------------------
# Beam ranking
# ---------------------------------------------------------------------------

def rank_beam(states, mode='volume+prior', alpha=0.02):
    """
    Sort beam states from best to worst.

    Modes:
      'volume':        pure packed volume ratio
      'volume+prior':  packed ratio + alpha * normalized_prior (recommended)

    Args:
        states: list of BeamState
        mode:   scoring mode string
        alpha:  weight for prior score term (keep small, 0.01-0.05)

    Returns:
        Sorted list (best first)
    """
    if mode == 'volume':
        return sorted(states, key=lambda s: s.packed_ratio, reverse=True)
    elif mode == 'volume+prior':
        # Normalize prior by step count to avoid unbounded accumulation
        def score(s):
            steps = max(len(s.history), 1)
            return s.packed_ratio + alpha * (s.prior_score / steps)
        return sorted(states, key=score, reverse=True)
    else:
        return sorted(states, key=lambda s: s.packed_ratio, reverse=True)


# ---------------------------------------------------------------------------
# Greedy search (beam_width = 1, fastest debug path)
# ---------------------------------------------------------------------------

def greedy_search(env, model, args, device):
    """
    Greedy beam search with beam_width=1.
    Useful for debugging and as a fast baseline.
    """
    args_copy = copy.copy(args)
    args_copy.beam_width = 1
    return beam_search(env, model, args_copy, device)


# ---------------------------------------------------------------------------
# Main beam search
# ---------------------------------------------------------------------------

def beam_search(env, model, args, device):
    """
    Offline 3D-BPP beam search.

    At each step:
      1. For each beam state: expand with top-K items × top-M placements.
      2. Pool all children, rank by score, keep top beam_width.
      3. Repeat until all beam states are done (empty remaining or no moves).

    Returns the best BeamState after the search.

    Args:
        env:    PackingOfflineDiscrete - freshly reset
        model:  DRL_GAT in eval mode
        args:   namespace with beam_width, topk_items, topk_leaves,
                           max_depth, search_scoring, normFactor, etc.
        device: torch device

    Returns:
        best BeamState
    """
    initial = BeamState(
        env=env.clone(),
        packed_ratio=0.0,
        packed_count=0,
    )
    beam = [initial]

    max_depth = getattr(args, 'max_depth', 1000)
    beam_width = getattr(args, 'beam_width', 8)
    scoring_mode = getattr(args, 'search_scoring', 'volume+prior')

    for step in range(max_depth):
        # Check if all beam states are terminal
        active = [s for s in beam if not s.env.done()]
        if not active:
            break

        expanded = []

        for state in beam:
            if state.env.done():
                # Keep terminal states in the pool so they can win if beam is full
                expanded.append(state)
                continue

            children = expand_state(state, model, args, device)
            if children:
                expanded.extend(children)
            else:
                # This state has no moves — treat as terminal
                expanded.append(state)

        if not expanded:
            break

        # Prune beam
        beam = rank_beam(expanded, mode=scoring_mode)[:beam_width]

    # Return single best state
    final_ranked = rank_beam(beam, mode=scoring_mode)
    return final_ranked[0]
