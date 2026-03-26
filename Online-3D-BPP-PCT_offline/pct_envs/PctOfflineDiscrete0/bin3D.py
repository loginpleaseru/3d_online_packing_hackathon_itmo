from .space import Space
import numpy as np
import gym
from .binCreator import OfflineRandomBoxCreator, OfflineLoadBoxCreator
import torch
import copy
import random


class PackingOfflineDiscrete(gym.Env):
    """
    Offline 3D Bin Packing environment.

    Unlike the online PackingDiscrete, all items are known upfront. The external
    search/policy loop is responsible for choosing both:
      1. Which item to place next (from get_remaining_items())
      2. Where to place it (from get_feasible_leaf_nodes_for_item(item))

    This class provides the core simulation: geometry, EMS maintenance, feasibility
    checking, and deep-copy cloning for beam search.
    """

    def __init__(self,
                 setting,
                 container_size=(10, 10, 10),
                 item_set=None,
                 data_name=None,
                 load_test_data=False,
                 internal_node_holder=80,
                 leaf_node_holder=50,
                 LNES='EMS',
                 num_items=50,
                 **kwargs):

        self.internal_node_holder = internal_node_holder
        self.leaf_node_holder = leaf_node_holder
        self.next_holder = 1  # kept for observation compatibility with the model

        self.bin_size = list(container_size)
        self.setting = setting
        self.item_set = item_set
        self.LNES = LNES
        self.num_items = num_items

        if self.setting == 2:
            self.orientation = 6
        else:
            self.orientation = 2

        size_minimum = np.min(np.array(item_set)) if item_set is not None else 1
        self.space = Space(*self.bin_size, size_minimum, self.internal_node_holder)

        # Box creator: offline version holds all items upfront
        if load_test_data:
            self.box_creator = OfflineLoadBoxCreator(data_name, num_items=num_items)
        else:
            assert item_set is not None
            self.box_creator = OfflineRandomBoxCreator(item_set, num_items=num_items)

        self.test = load_test_data

        # Gym observation space (compatible with the existing model interface)
        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=self.space.height,
            shape=((self.internal_node_holder + self.leaf_node_holder + self.next_holder) * 9,)
        )
        self.action_space = gym.spaces.Discrete(self.leaf_node_holder)

        self.next_box_vec = np.zeros((self.next_holder, 9))
        self.packed = []

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------

    def seed(self, seed=None):
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            random.seed(seed)
            self.SEED = seed
        return [seed]

    def reset(self):
        """Reset environment. Samples (or loads) a fresh full episode item list."""
        self.box_creator.reset()
        self.packed = []
        self.space.reset()
        return None  # Offline env doesn't use a gym observation for the solver loop

    # ------------------------------------------------------------------
    # Core offline API
    # ------------------------------------------------------------------

    def get_remaining_items(self):
        """Return the current list of remaining items (each is a 3-element list [x,y,z])."""
        return self.box_creator.get_remaining()

    def get_feasible_leaf_nodes_for_item(self, item, shuffle=False):
        """
        Generate and feasibility-check EMS candidate placements for a given item.

        Returns a numpy array of shape (leaf_node_holder, 9) where valid entries have
        last column = 1. This matches the format expected by the attention_model.

        Args:
            item: list/tuple of [x, y, z] item dimensions
            shuffle: whether to shuffle candidates (False for deterministic search)

        Returns:
            leaf_node_vec: np.ndarray of shape (leaf_node_holder, 9)
        """
        item = list(item)

        if self.LNES == 'EMS':
            all_positions = self.space.EMSPoint(item, self.setting)
        elif self.LNES == 'EV':
            all_positions = self.space.EventPoint(item, self.setting)
        elif self.LNES == 'EP':
            all_positions = self.space.ExtremePoint2D(item, self.setting)
        elif self.LNES == 'CP':
            all_positions = self.space.CornerPoint(item, self.setting)
        elif self.LNES == 'FC':
            all_positions = self.space.FullCoord(item, self.setting)
        else:
            raise ValueError(f"Unknown LNES: {self.LNES}")

        if len(all_positions) == 0:
            return np.zeros((self.leaf_node_holder, 9))

        if shuffle:
            np.random.shuffle(all_positions)

        leaf_node_idx = 0
        leaf_node_vec = np.zeros((self.leaf_node_holder, 9))
        tmp_list = []

        density = 1  # setting 2: no density; settings 1/3 use density but we default 1 here

        for position in all_positions:
            xs, ys, zs, xe, ye, ze = position
            x = xe - xs
            y = ye - ys
            z = ze - zs

            if self.space.drop_box_virtual([x, y, z], (xs, ys), False, density, self.setting):
                tmp_list.append([xs, ys, zs, xe, ye, self.bin_size[2], 0, 0, 1])
                leaf_node_idx += 1

            if leaf_node_idx >= self.leaf_node_holder:
                break

        if len(tmp_list) > 0:
            leaf_node_vec[0:len(tmp_list)] = np.array(tmp_list)

        return leaf_node_vec

    def has_feasible_placement_for_item(self, item):
        """Quick check: does this item have at least one feasible placement?"""
        item = list(item)
        leafs = self.get_feasible_leaf_nodes_for_item(item)
        return np.any(leafs[:, -1] > 0)

    def has_any_feasible_move(self):
        """Check if any remaining item has at least one feasible placement."""
        for item in self.get_remaining_items():
            if self.has_feasible_placement_for_item(item):
                return True
        return False

    def done(self):
        """Episode is done when no items remain or no feasible move exists."""
        if self.box_creator.is_empty():
            return True
        return not self.has_any_feasible_move()

    def leaf_node_to_action_for_item(self, item, leaf_node):
        """
        Convert a leaf node (placement descriptor) to (action, oriented_box) for a specific item.

        This is the offline equivalent of LeafNode2Action in the online env, but explicitly
        takes the item so orientation recovery is unambiguous.

        Args:
            item: [x, y, z] item dimensions (original, unsorted)
            leaf_node: array of length >= 6 [xs, ys, zs, xe, ye, ...]

        Returns:
            action: (rotation_flag, lx, ly)
            next_box: (placed_x, placed_y, placed_z) oriented dimensions
        """
        if np.sum(leaf_node[0:6]) == 0:
            return (0, 0, 0), tuple(item)

        xs, ys, zs, xe, ye = leaf_node[0], leaf_node[1], leaf_node[2], leaf_node[3], leaf_node[4]
        placed_x = int(round(xe - xs))
        placed_y = int(round(ye - ys))

        # Recover z from the item: remove placed_x and placed_y from item dimensions
        item_dims = [int(d) for d in item]
        remaining = list(item_dims)
        try:
            remaining.remove(placed_x)
            remaining.remove(placed_y)
            placed_z = remaining[0]
        except (ValueError, IndexError):
            # Fallback: try with sorted item dims
            sorted_item = sorted(item_dims)
            placed_z = sorted_item[0]  # minimum dimension as fallback

        action = (0, int(xs), int(ys))
        next_box = (placed_x, placed_y, placed_z)
        return action, next_box

    def place_item_by_index(self, item_idx, leaf_node):
        """
        Place the item at item_idx using the given leaf_node placement.

        Commits the placement to the space, updates EMS, removes item from remaining list.

        Args:
            item_idx: index into the current remaining item list
            leaf_node: array of shape (9,) - a row from get_feasible_leaf_nodes_for_item()

        Returns:
            success: bool - whether placement was committed
        """
        remaining = self.box_creator.get_remaining()
        assert 0 <= item_idx < len(remaining), f"item_idx {item_idx} out of range"
        item = remaining[item_idx]

        action, next_box = self.leaf_node_to_action_for_item(item, leaf_node)
        rotation_flag, lx, ly = action
        density = 1

        succeeded = self.space.drop_box(next_box, (lx, ly), rotation_flag, density, self.setting)

        if not succeeded:
            return False

        # Update EMS incrementally
        packed_box = self.space.boxes[-1]
        if self.LNES == 'EMS':
            self.space.GENEMS([
                packed_box.lx, packed_box.ly, packed_box.lz,
                packed_box.lx + packed_box.x,
                packed_box.ly + packed_box.y,
                packed_box.lz + packed_box.z
            ])

        self.packed.append([
            packed_box.x, packed_box.y, packed_box.z,
            packed_box.lx, packed_box.ly, packed_box.lz, 0
        ])

        # Remove the placed item from the remaining list
        self.box_creator.remove_box(item_idx)
        return True

    def clone(self):
        """Return a deep copy of this environment for beam search branching."""
        return copy.deepcopy(self)

    def get_packed_ratio(self):
        """Current packing utilization (0 to 1)."""
        return self.space.get_ratio()

    def get_packed_count(self):
        """Number of items successfully packed."""
        return len(self.space.boxes)

    def get_box_vec(self):
        """Return the internal node (packed boxes) vector for model input."""
        return self.space.box_vec.copy()

    # ------------------------------------------------------------------
    # Observation for model (used by offline_policy_adapter.py)
    # ------------------------------------------------------------------

    def build_model_observation(self, item):
        """
        Build the exact padded observation tensor for the AttentionModel for a given item.

        Layout: [internal_nodes (80x9)] + [leaf_nodes (50x9)] + [next_item (1x9)]
        Each node's last column is the full_mask: 1 = valid, 0 = padding.

        Returns:
            obs_flat: np.ndarray of shape ((internal_node_holder + leaf_node_holder + 1) * 9,)
            leaf_node_vec: np.ndarray of shape (leaf_node_holder, 9) for decoding chosen placement
        """
        item = list(item)

        # Internal nodes: packed box vectors (last column is mask, already set by space)
        internal_nodes = self.space.box_vec.copy()

        # Leaf nodes: feasibility-checked placements for chosen item
        leaf_node_vec = self.get_feasible_leaf_nodes_for_item(item)

        # Next item: sorted(item) in positions [3:6], density in [0], mask in [-1]
        next_box_vec = np.zeros((self.next_holder, 9))
        sorted_item = sorted(item)
        next_box_vec[0, 3:6] = sorted_item  # x, y, z sorted ascending
        next_box_vec[0, 0] = 1              # density = 1 for setting 2
        next_box_vec[0, -1] = 1             # mask = 1 (valid)

        obs_flat = np.reshape(
            np.concatenate((internal_nodes, leaf_node_vec, next_box_vec)),
            (-1,)
        )
        return obs_flat, leaf_node_vec

    # ------------------------------------------------------------------
    # Gym step (optional compatibility shim - not used by beam search)
    # ------------------------------------------------------------------

    def step(self, action):
        """
        Basic gym-compatible step. Action is a leaf node index into the current
        item (first remaining item is treated as current for compatibility).
        Not the primary interface for offline solving.
        """
        remaining = self.get_remaining_items()
        if len(remaining) == 0:
            info = {'counter': self.get_packed_count(), 'ratio': self.get_packed_ratio()}
            return None, 0.0, True, info

        item = remaining[0]
        leaf_nodes = self.get_feasible_leaf_nodes_for_item(item)

        if isinstance(action, (int, np.integer)):
            leaf_node = leaf_nodes[action]
        else:
            leaf_node = action  # raw leaf node array

        success = self.place_item_by_index(0, leaf_node)

        done = self.done()
        ratio = self.get_packed_ratio()
        info = {'counter': self.get_packed_count(), 'ratio': ratio}
        reward = 0.0 if not success else (item[0] * item[1] * item[2]) / (
            self.bin_size[0] * self.bin_size[1] * self.bin_size[2]) * 10
        return None, reward, done, info
