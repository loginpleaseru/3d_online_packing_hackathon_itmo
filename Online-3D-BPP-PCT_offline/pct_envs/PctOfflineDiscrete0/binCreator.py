import numpy as np
import copy
import torch


class OfflineBoxCreator(object):
    """Base class for offline box creators. Holds a full episode item list upfront."""

    def __init__(self):
        self.box_list = []

    def reset(self):
        self.box_list = []

    def get_remaining(self):
        """Return a deep copy of the remaining item list."""
        return copy.deepcopy(self.box_list)

    def remove_box(self, idx):
        """Remove the item at the given index from the remaining list."""
        assert 0 <= idx < len(self.box_list), f"Index {idx} out of range (len={len(self.box_list)})"
        self.box_list.pop(idx)

    def is_empty(self):
        return len(self.box_list) == 0

    def __len__(self):
        return len(self.box_list)


class OfflineRandomBoxCreator(OfflineBoxCreator):
    """Generates a full episode of random items upfront from a given item_size_set."""
    default_box_set = []
    for i in range(5):
        for j in range(5):
            for k in range(5):
                default_box_set.append((2 + i, 2 + j, 2 + k))

    def __init__(self, box_size_set=None, num_items=50):
        super().__init__()
        self.box_set = box_size_set if box_size_set is not None else OfflineRandomBoxCreator.default_box_set
        self.num_items = num_items

    def reset(self):
        self.box_list = []
        for _ in range(self.num_items):
            idx = np.random.randint(0, len(self.box_set))
            self.box_list.append(list(self.box_set[idx]))


class OfflineLoadBoxCreator(OfflineBoxCreator):
    """Loads offline episodes from a pre-generated dataset file (torch-saved list of item lists)."""

    def __init__(self, data_name=None, num_items=None):
        super().__init__()
        assert data_name is not None, "data_name must be specified for OfflineLoadBoxCreator"
        self.data_name = data_name
        self.box_trajs = torch.load(data_name)
        self.traj_nums = len(self.box_trajs)
        self.num_items = num_items
        self.index = -1
        print(f"Loaded offline dataset: {data_name} ({self.traj_nums} episodes)")

    def reset(self, index=None):
        if index is None:
            self.index = (self.index + 1) % self.traj_nums
        else:
            self.index = index % self.traj_nums
        raw = self.box_trajs[self.index]
        # Accept both tensor rows and plain lists
        if hasattr(raw, 'tolist'):
            raw = raw.tolist()
        items = [list(item[:3]) for item in raw]
        if self.num_items is not None:
            items = items[:self.num_items]
        self.box_list = items
