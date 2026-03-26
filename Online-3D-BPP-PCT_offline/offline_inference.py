"""
offline_inference.py

Single-episode offline 3D bin packing solver.
Uses a pretrained online PCT model + beam search over item order.

Usage:
    python offline_inference.py \
        --load-model --model-path pretrained_models/setting2_discrete.pt \
        --num-items 50 --beam-width 8 --topk-items 8 --topk-leaves 6

For CPU-only (no GPU):
    python offline_inference.py \
        --load-model --model-path pretrained_models/setting2_discrete.pt \
        --num-items 50 --beam-width 4 --no-cuda
"""

import sys
import time
import numpy as np
import torch
import gym

from tools import get_args_offline, registration_envs, load_policy
from model import DRL_GAT
from offline_search import beam_search, greedy_search


def main():
    registration_envs()
    args = get_args_offline()

    # Device setup
    if args.no_cuda or args.device == 'cpu':
        device = torch.device('cpu')
    else:
        device = torch.device('cuda', args.device)
        torch.cuda.set_device(args.device)

    # Reproducibility
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Build offline environment
    env = gym.make(
        args.id,
        setting=args.setting,
        container_size=args.container_size,
        item_set=args.item_size_set,
        data_name=args.dataset_path if args.load_dataset else None,
        load_test_data=args.load_dataset,
        internal_node_holder=args.internal_node_holder,
        leaf_node_holder=args.leaf_node_holder,
        LNES=args.lnes,
        num_items=args.num_items,
    )

    # Build and optionally load model
    model = DRL_GAT(args).to(device)
    if args.load_model and args.model_path:
        model = load_policy(args.model_path, model)
        print(f'Loaded model from: {args.model_path}')
    else:
        print('WARNING: using random model weights (no --load-model / --model-path given)')
    model.eval()

    # Reset environment (samples full item list)
    env.reset()
    remaining_start = len(env.get_remaining_items())
    print(f'\nOffline episode: {remaining_start} items, '
          f'bin {args.container_size}, setting {args.setting}')
    print(f'Search: beam_width={args.beam_width}, '
          f'topk_items={args.topk_items}, topk_leaves={args.topk_leaves}\n')

    # Run beam search
    t0 = time.time()
    if args.beam_width == 1:
        best = greedy_search(env, model, args, device)
    else:
        best = beam_search(env, model, args, device)
    elapsed = time.time() - t0

    # Report results
    final_ratio = best.packed_ratio
    packed_count = best.packed_count
    remaining_count = len(best.env.get_remaining_items())
    container_vol = args.container_size[0] * args.container_size[1] * args.container_size[2]

    print('=' * 55)
    print(f'  Packing result')
    print('=' * 55)
    print(f'  Items packed       : {packed_count} / {remaining_start}')
    print(f'  Items remaining    : {remaining_count}')
    print(f'  Space utilization  : {final_ratio:.4f} ({final_ratio*100:.2f}%)')
    print(f'  Packed volume      : {final_ratio * container_vol:.1f} / {container_vol}')
    print(f'  Elapsed time       : {elapsed:.2f}s')
    print('=' * 55)

    return best


if __name__ == '__main__':
    main()
