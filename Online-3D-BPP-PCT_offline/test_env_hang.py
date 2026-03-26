import sys
import time

def log(msg):
    print(f"[{time.time():.2f}] {msg}")
    sys.stdout.flush()

try:
    log("Importing tools and registering envs...")
    from tools import registration_envs
    registration_envs()
    log("Importing gym...")
    import gym
    log("Importing numpy...")
    import numpy as np

    log("Setting up item set...")
    item_set = [(i,j,k) for i in range(1,6) for j in range(1,6) for k in range(1,6)]

    log("Calling gym.make()...")
    env = gym.make('PctOfflineDiscrete-v0', setting=2, container_size=[10,10,10],
                   item_set=item_set, internal_node_holder=80, leaf_node_holder=50, num_items=10)

    log("Creating test item...")
    item = [3, 4, 3]

    log("Calling env.reset()...")
    env.reset()
    
    log("Calling get_feasible_leaf_nodes_for_item()...")
    leafs = env.get_feasible_leaf_nodes_for_item(item)
    
    log("Counting valid leafs...")
    valid_count = int(np.sum(leafs[:, -1] > 0))
    log(f"Valid count: {valid_count}")
    
    log("Getting first valid index...")
    first_valid = np.where(leafs[:,-1] > 0)[0][0]
    
    log("Placing item...")
    success = env.place_item_by_index(0, leafs[first_valid])
    log(f"Success: {success}")
    
    log("Cloning env...")
    env2 = env.clone()
    log("Done all steps!")
    
except Exception as e:
    log(f"EXCEPTION: {e}")
    import traceback
    traceback.print_exc()

