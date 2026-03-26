"""
offline_policy_adapter.py

Bridge between the offline environment and the pretrained PCT AttentionModel.
Constructs the exact observation tensor format the model expects and extracts
placement scores (probabilities + value estimate).

Key correctness points:
  - internal_nodes: space.box_vec (holder x 9), last col is valid mask
  - leaf_nodes: feasibility-checked via get_feasible_leaf_nodes_for_item(), (holder x 9)
  - next_item: sorted(item) in [3:6], density in [0], mask 1 in [-1]
  - full_mask in observation last column: 1 = valid, 0 = padding
"""

import numpy as np
import torch


def build_placement_observation(env, item, args):
    """
    Build the flat observation tensor for the AttentionModel for a specific chosen item.

    The tensor layout is exactly what the online env produces:
      cols 0..internal_node_holder-1  :  internal nodes (packed boxes)
      cols internal_node_holder..+leaf_node_holder-1  :  leaf nodes (placements)
      final 1 row  :  next_item (the chosen item)

    Each row is 9 floats. The last column is the full_mask (1=valid, 0=padding).

    Args:
        env:  PackingOfflineDiscrete instance
        item: list/tuple [x, y, z] - the item chosen for placement
        args: namespace with internal_node_holder, leaf_node_holder

    Returns:
        obs_flat:      np.ndarray of shape (total_nodes * 9,) for model input
        leaf_node_vec: np.ndarray of shape (leaf_node_holder, 9) for decoding chosen leaf
    """
    # --- Internal nodes (packed boxes) ---
    # space.box_vec already has last col = 1 for valid, 0 for padding
    internal_nodes = env.space.box_vec[:args.internal_node_holder].copy()

    # --- Leaf nodes (candidate placements for the chosen item) ---
    leaf_node_vec = env.get_feasible_leaf_nodes_for_item(list(item))  # (holder, 9)

    # --- Next item node ---
    # Match online env: sorted dims in [3:6], density=1 in [0], mask=1 in [-1]
    next_box_vec = np.zeros((1, 9))
    sorted_item = sorted([int(d) for d in item])
    next_box_vec[0, 3:6] = sorted_item   # x, y, z ascending
    next_box_vec[0, 0] = 1               # density = 1 (setting 2)
    next_box_vec[0, -1] = 1             # full_mask = 1 (valid node)

    obs_flat = np.reshape(
        np.concatenate((internal_nodes, leaf_node_vec, next_box_vec)),
        (-1,)
    )
    return obs_flat, leaf_node_vec


def score_placement(model, env, item, args, device):
    """
    Score candidate placements for a chosen item using the pretrained PCT model.

    Args:
        model:  DRL_GAT instance (pretrained, eval mode)
        env:    PackingOfflineDiscrete instance
        item:   list/tuple [x, y, z]
        args:   namespace with internal_node_holder, leaf_node_holder, normFactor
        device: torch device

    Returns:
        probs:         np.ndarray of shape (leaf_node_holder,) - placement probabilities
        leaf_node_vec: np.ndarray of shape (leaf_node_holder, 9) - the candidate placements
        value:         float - critic's value estimate for this state
    """
    obs_flat, leaf_node_vec = build_placement_observation(env, item, args)

    # Reshape to (batch=1, total_nodes, 9) as expected by attention_model
    total_nodes = args.internal_node_holder + args.leaf_node_holder + 1
    obs_tensor = torch.FloatTensor(obs_flat).to(device).reshape(1, total_nodes, 9)

    with torch.no_grad():
        action_log_prob, selected, dist_entropy, value = model(
            obs_tensor,
            deterministic=True,
            normFactor=args.normFactor
        )

    # Extract probability distribution from a fresh forward pass in a way that
    # gives us per-leaf scores. We re-run the actor's _inner to get log_p.
    # Easier: run again asking for probs via the distribution.
    obs_again = torch.FloatTensor(obs_flat).to(device).reshape(1, total_nodes, 9)
    with torch.no_grad():
        # Call actor directly for probabilities
        probs_tensor, _, _, _, dist = _get_placement_probs(model, obs_again, args)

    probs = probs_tensor.squeeze(0).cpu().numpy()  # (leaf_node_holder,)
    val = value.item() if hasattr(value, 'item') else float(value)

    return probs, leaf_node_vec, val


def _get_placement_probs(model, obs_tensor, args):
    """
    Internal: run actor forward, return (probs, selected, entropy, value, dist).
    probs is over leaf_node_holder positions only.
    """
    from tools import observation_decode_leaf_node

    with torch.no_grad():
        internal_nodes, leaf_nodes, next_item, invalid_leaf_nodes, full_mask = \
            observation_decode_leaf_node(
                obs_tensor,
                args.internal_node_holder,
                args.internal_node_length,
                args.leaf_node_holder
            )

        leaf_node_mask = 1 - invalid_leaf_nodes
        valid_length = full_mask.sum(1)
        full_mask_inv = 1 - full_mask

        batch_size = obs_tensor.size(0)
        graph_size = obs_tensor.size(1)
        internal_nodes_size = internal_nodes.size(1)
        leaf_node_size = leaf_nodes.size(1)
        next_size = next_item.size(1)

        actor = model.actor
        nf = args.normFactor

        internal_inputs = internal_nodes.contiguous().view(
            batch_size * internal_nodes_size, args.internal_node_length) * nf
        leaf_inputs = leaf_nodes.contiguous().view(
            batch_size * leaf_node_size, 8) * nf
        current_inputs = next_item.contiguous().view(
            batch_size * next_size, 6) * nf

        internal_emb = actor.init_internal_node_embed(internal_inputs).reshape(
            (batch_size, -1, actor.embedding_dim))
        leaf_emb = actor.init_leaf_node_embed(leaf_inputs).reshape(
            (batch_size, -1, actor.embedding_dim))
        next_emb = actor.init_next_embed(current_inputs.squeeze(-1) if current_inputs.dim() > 2
                                         else current_inputs).reshape(
            batch_size, -1, actor.embedding_dim)

        init_embedding = torch.cat(
            (internal_emb, leaf_emb, next_emb), dim=1
        ).view(batch_size * graph_size, actor.embedding_dim)

        embeddings, _ = actor.embedder(init_embedding, mask=full_mask_inv, evaluate=False)
        embedding_shape = (batch_size, graph_size, embeddings.shape[-1])

        log_p, action_log_prob, selected, dist_entropy, dist, hidden = actor._inner(
            embeddings,
            deterministic=True,
            shape=embedding_shape,
            mask=leaf_node_mask,
            full_mask=full_mask_inv,
            valid_length=valid_length
        )

    return log_p, selected, dist_entropy, hidden, dist
