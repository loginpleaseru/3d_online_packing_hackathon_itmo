"""
offline_eval.py

Batch evaluation of the offline 3D bin packing solver over multiple episodes.
Reports mean space utilization, mean packed item count, and runtime.

Usage:
    python offline_eval.py \
        --load-model --model-path pretrained_models/setting2_discrete.pt \
        --evaluation-episodes 100 \
        --num-items 50 --beam-width 4 --topk-items 8 --topk-leaves 6

For a quick test on CPU:
    python offline_eval.py \
        --load-model --model-path pretrained_models/setting2_discrete.pt \
        --evaluation-episodes 5 --num-items 50 --beam-width 1 --no-cuda --verbose
"""

import sys
import time
import numpy as np
import torch
import gym

from tools import get_args_offline, registration_envs, load_policy
from model import DRL_GAT
from offline_search import beam_search, greedy_search


def run_episode(env, model, args, device):
    """Run one offline episode with beam/greedy search. Returns dict of stats."""
    env.reset()
    n_items = len(env.get_remaining_items())

    t0 = time.time()
    if args.beam_width == 1:
        best = greedy_search(env, model, args, device)
    else:
        best = beam_search(env, model, args, device)
    elapsed = time.time() - t0

    return {
        'ratio': best.packed_ratio,
        'packed': best.packed_count,
        'remaining': len(best.env.get_remaining_items()),
        'total_items': n_items,
        'time': elapsed,
    }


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

    # Build env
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

    # Build and load model
    model = DRL_GAT(args).to(device)
    if args.load_model and args.model_path:
        model = load_policy(args.model_path, model)
        print(f'Loaded model: {args.model_path}')
    else:
        print('WARNING: using random weights (no --load-model / --model-path given)')
    model.eval()

    n_episodes = args.evaluation_episodes
    print(f'\nEvaluating {n_episodes} offline episodes')
    print(f'Items/episode={args.num_items}, beam_width={args.beam_width}, '
          f'topk_items={args.topk_items}, topk_leaves={args.topk_leaves}')
    print(f'Setting={args.setting}, LNES={args.lnes}')
    print('-' * 55)

    ratios = []
    packed_counts = []
    times = []

    for ep in range(n_episodes):
        stats = run_episode(env, model, args, device)
        ratios.append(stats['ratio'])
        packed_counts.append(stats['packed'])
        times.append(stats['time'])

        if args.verbose or (ep + 1) % max(1, n_episodes // 10) == 0:
            print(f'  Episode {ep+1:4d}/{n_episodes}: '
                  f'ratio={stats["ratio"]:.4f}  '
                  f'packed={stats["packed"]}/{stats["total_items"]}  '
                  f'time={stats["time"]:.2f}s')

    print('=' * 55)
    print('  Evaluation Summary')
    print('=' * 55)
    print(f'  Episodes           : {n_episodes}')
    print(f'  Mean utilization   : {np.mean(ratios):.4f} ({np.mean(ratios)*100:.2f}%)')
    print(f'  Std  utilization   : {np.std(ratios):.4f}')
    print(f'  Max  utilization   : {np.max(ratios):.4f}')
    print(f'  Min  utilization   : {np.min(ratios):.4f}')
    print(f'  Mean packed items  : {np.mean(packed_counts):.1f} / {args.num_items}')
    print(f'  Mean time/episode  : {np.mean(times):.2f}s')
    print('=' * 55)


if __name__ == '__main__':
    main()
