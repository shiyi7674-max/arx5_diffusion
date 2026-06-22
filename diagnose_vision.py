"""
Diagnose whether the model is actually using visual information.

Tests two scenarios with the SAME robot state but DIFFERENT images:
1. Run inference normally
2. Run inference with images from a DIFFERENT episode (different glue stick position)

If both produce nearly identical actions → model ignores vision (memorization)
If actions differ significantly → model uses vision correctly

Usage:
    python diagnose_vision.py -i <checkpoint_path> -d data/glue_random
"""
import sys
import numpy as np
import torch
import dill
import hydra
import os
from omegaconf import OmegaConf

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT_DIR, 'diffusion_policy'))

from diffusion_policy.dataset.arx5_image_dataset import Arx5ImageDataset
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.common.pytorch_util import dict_apply

OmegaConf.register_new_resolver("eval", eval, replace=True)

import click

@click.command()
@click.option('--input', '-i', required=True, help='Path to checkpoint')
@click.option('--dataset', '-d', required=True, help='Path to dataset directory')
def main(input, dataset):
    # Load checkpoint
    ckpt_path = input
    if not ckpt_path.endswith('.ckpt'):
        ckpt_path = os.path.join(ckpt_path, 'checkpoints', 'latest.ckpt')
    payload = torch.load(open(ckpt_path, 'rb'), map_location='cpu', pickle_module=dill)
    cfg = payload['cfg']

    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg)
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)

    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load dataset to get the normalizer
    dataset_cfg = cfg.task.dataset
    dataset_cfg['dataset_path'] = dataset
    ds = hydra.utils.instantiate(dataset_cfg)
    normalizer = ds.get_normalizer()
    policy.set_normalizer(normalizer)

    # Move to GPU AFTER setting normalizer (normalizer params are on CPU)
    policy.eval().to(device)

    # Get two samples from different episodes
    print(f"Dataset has {ds.replay_buffer.n_episodes} episodes")
    print(f"Episode lengths: {ds.replay_buffer.episode_lengths}")

    # Find samples from different episodes
    ep1_start = 0
    ep1_end = ds.replay_buffer.episode_ends[0]
    ep2_start = ds.replay_buffer.episode_ends[0]
    ep2_end = ds.replay_buffer.episode_ends[1] if len(ds.replay_buffer.episode_ends) > 1 else ep1_end

    print(f"\nEpisode 0: steps {ep1_start}-{ep1_end}")
    print(f"Episode 1: steps {ep2_start}-{ep2_end}")

    # Get 2 consecutive obs from episode 0
    idx_ep0 = ep1_start  # first sample from episode 0
    sample_ep0 = ds[idx_ep0]
    obs_ep0 = sample_ep0['obs']

    # Get 2 consecutive obs from episode 1
    idx_ep1 = ep2_start  # first sample from episode 1
    sample_ep1 = ds[idx_ep1]
    obs_ep1 = sample_ep1['obs']

    print(f"\nObs keys: {list(obs_ep0.keys())}")
    for k in obs_ep0:
        print(f"  {k}: shape={obs_ep0[k].shape}")

    # Test 1: Normal inference with episode 0 obs
    with torch.no_grad():
        input0 = dict_apply(obs_ep0, lambda x: x.unsqueeze(0).to(device))
        result0 = policy.predict_action(input0)
        action0 = result0['action'][0].cpu().numpy()

    # Test 2: Swap images — use episode 1 images + episode 0 robot state
    obs_hybrid = dict(obs_ep0)  # copy
    for k in ds.rgb_keys:
        obs_hybrid[k] = obs_ep1[k]  # replace images with episode 1

    with torch.no_grad():
        input1 = dict_apply(obs_hybrid, lambda x: x.unsqueeze(0).to(device))
        result1 = policy.predict_action(input1)
        action1 = result1['action'][0].cpu().numpy()

    # Compare
    diff = np.abs(action0 - action1)
    print("\n" + "=" * 60)
    print("ACTION COMPARISON")
    print("=" * 60)
    print(f"{'Step':<6} {'Δxyz(mm)':<12} {'Δrot':<12} {'Δgripper':<12}")
    for i in range(len(action0)):
        d_pos = np.linalg.norm(diff[i, :3]) * 1000  # mm
        d_rot = np.linalg.norm(diff[i, 3:6])
        d_grip = diff[i, 6]
        print(f"{i:<6} {d_pos:<12.1f} {d_rot:<12.4f} {d_grip:<12.4f}")

    avg_pos_diff = np.mean([np.linalg.norm(diff[i, :3]) * 1000 for i in range(len(action0))])
    print(f"\nAverage position difference: {avg_pos_diff:.1f} mm")

    if avg_pos_diff < 5:
        print("\n⚠️  WARNING: Actions nearly identical → Model is IGNORING visual input!")
        print("   The policy is memorizing trajectories, not using vision.")
        print("   Suggestions:")
        print("   1. Reduce crop size or set crop_shape: null")
        print("   2. Try obs_as_global_cond: False")
        print("   3. Increase n_obs_steps to 4+")
        print("   4. Collect more varied demonstration data")
    elif avg_pos_diff < 20:
        print("\n⚠️  Moderate visual sensitivity — model partially uses vision")
        print("   May need stronger visual conditioning or more data")
    else:
        print("\n✅ Model IS using visual information")
        print("   Generalization issue likely elsewhere (data quality, coverage, etc.)")

    # Also show per-camera image stats to verify images are different
    print("\n" + "=" * 60)
    print("IMAGE STATISTICS (verifying images are different)")
    print("=" * 60)
    for k in ds.rgb_keys:
        mean0 = obs_ep0[k].mean()
        mean1 = obs_ep1[k].mean()
        diff_img = np.abs(obs_ep0[k] - obs_ep1[k]).mean()
        print(f"  {k}: mean_ep0={mean0:.4f}, mean_ep1={mean1:.4f}, diff={diff_img:.4f}")

if __name__ == '__main__':
    main()