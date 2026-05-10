"""
ARX5 Image Dataset for Diffusion Policy Training

Loads data from zarr replay buffer collected by the data collection script.
Based on real_pusht_image_dataset.py structure.
"""

from typing import Dict, List, Optional
import torch
import numpy as np
import zarr
import os
import shutil
from filelock import FileLock
from threadpoolctl import threadpool_limits
from omegaconf import OmegaConf
import cv2
import json
import hashlib
import copy

from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import SequenceSampler, get_val_mask, downsample_mask
from diffusion_policy.real_world.real_data_conversion import real_data_to_replay_buffer
from diffusion_policy.common.normalize_util import get_image_range_normalizer


class Arx5ImageDataset(BaseImageDataset):
    """
    Dataset for ARX5 robot with multi-camera image observations.
    
    Expected zarr replay buffer structure:
    - camera0_rgb: (N, H, W, C) uint8 images from first RealSense
    - camera1_rgb: (N, H, W, C) uint8 images from second RealSense  
    - camera2_rgb: (N, H, W, C) uint8 images from wrist USB camera
    - robot0_eef_pos: (N, 3) end-effector position
    - robot0_eef_rot_axis_angle: (N, 3) end-effector orientation
    - robot0_gripper_width: (N, 1) gripper width
    - action: (N, 7) actions [x, y, z, rx, ry, rz, gripper]
    - timestamp: (N,) timestamps
    """
    
    def __init__(
        self,
        shape_meta: dict,
        dataset_path: str,
        horizon: int = 1,
        pad_before: int = 0,
        pad_after: int = 0,
        n_obs_steps: Optional[int] = None,
        n_latency_steps: int = 0,
        use_cache: bool = False,
        seed: int = 42,
        val_ratio: float = 0.0,
        max_train_episodes: Optional[int] = None,
        delta_action: bool = False,
    ):
        # super().__init__()
        #assert os.path.isdir(dataset_path)
        assert os.path.exists(dataset_path)
        # Load or create cached replay buffer
        replay_buffer = None
        if use_cache:
            # fingerprint shape_meta
            shape_meta_json = json.dumps(OmegaConf.to_container(shape_meta), sort_keys=True)
            shape_meta_hash = hashlib.md5(shape_meta_json.encode('utf-8')).hexdigest()
            cache_zarr_path = os.path.join(dataset_path, shape_meta_hash + '.zarr.zip')
            cache_lock_path = cache_zarr_path + '.lock'
            print('Acquiring lock on cache.')
            with FileLock(cache_lock_path):
                if not os.path.exists(cache_zarr_path):
                    # cache does not exist
                    try:
                        print('Cache does not exist. Creating!')
                        replay_buffer = _get_replay_buffer(
                            dataset_path=dataset_path,
                            shape_meta=shape_meta,
                            store=zarr.MemoryStore()
                        )
                        print('Saving cache to disk.')
                        with zarr.ZipStore(cache_zarr_path) as zip_store:
                            replay_buffer.save_to_store(store=zip_store)
                    except Exception as e:
                        if os.path.exists(cache_zarr_path):
                            shutil.rmtree(cache_zarr_path)
                        raise e
                else:
                    print('Loading cached ReplayBuffer from Disk.')
                    with zarr.ZipStore(cache_zarr_path, mode='r') as zip_store:
                        replay_buffer = ReplayBuffer.copy_from_store(
                            src_store=zip_store, store=zarr.MemoryStore())
                    print('Loaded!')
        else:
            replay_buffer = _get_replay_buffer(
                dataset_path=dataset_path,
                shape_meta=shape_meta,
                store=zarr.MemoryStore()
            )
        
        # Handle delta action if requested
        if delta_action:
            # replace action as relative to previous frame
            actions = replay_buffer['action'][:]
            # ARX5 has 7D action space [x, y, z, rx, ry, rz, gripper]
            # Only compute delta for pose (first 6 dims), keep gripper absolute
            actions_diff = np.zeros_like(actions)
            episode_ends = replay_buffer.episode_ends[:]
            for i in range(len(episode_ends)):
                start = 0
                if i > 0:
                    start = episode_ends[i-1]
                end = episode_ends[i]
                # delta action is the difference between previous desired position and the current
                # it should be scheduled at the previous timestep for the current timestep
                # to ensure consistency with positional mode
                actions_diff[start+1:end, :6] = np.diff(actions[start:end, :6], axis=0)
                actions_diff[:, 6] = actions[:, 6]  # keep gripper absolute
            replay_buffer['action'][:] = actions_diff
        
        # Parse shape_meta to get RGB and low_dim keys
        rgb_keys = list()
        lowdim_keys = list()
        obs_shape_meta = shape_meta['obs']
        for key, attr in obs_shape_meta.items():
            type_ = attr.get('type', 'low_dim')
            if type_ == 'rgb':
                rgb_keys.append(key)
            elif type_ == 'low_dim':
                lowdim_keys.append(key)
        
        # Build key_first_k dict to only take first k obs from images and lowdim
        key_first_k = dict()
        if n_obs_steps is not None:
            # only take first k obs from images
            for key in rgb_keys + lowdim_keys:
                key_first_k[key] = n_obs_steps
        
        # Create train/val mask
        val_mask = get_val_mask(
            n_episodes=replay_buffer.n_episodes, 
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask
        train_mask = downsample_mask(
            mask=train_mask, 
            max_n=max_train_episodes, 
            seed=seed)
        
        # Create sampler
        sampler = SequenceSampler(
            replay_buffer=replay_buffer, 
            sequence_length=horizon + n_latency_steps,
            pad_before=pad_before, 
            pad_after=pad_after,
            episode_mask=train_mask,
            key_first_k=key_first_k)
        
        self.replay_buffer = replay_buffer
        self.sampler = sampler
        self.shape_meta = shape_meta
        
        rgb_keys = [k for k in rgb_keys if k in replay_buffer]
        self.rgb_keys = rgb_keys
        
        #self.lowdim_keys = lowdim_keys
        self.lowdim_keys = [k for k in lowdim_keys if k in replay_buffer]
        self.n_obs_steps = n_obs_steps
        self.val_mask = val_mask
        self.horizon = horizon
        self.n_latency_steps = n_latency_steps
        self.pad_before = pad_before
        self.pad_after = pad_after
    
    
    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer, 
            sequence_length=self.horizon + self.n_latency_steps,
            pad_before=self.pad_before, 
            pad_after=self.pad_after,
            episode_mask=self.val_mask
            )
        val_set.val_mask = ~self.val_mask
        return val_set

    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        normalizer = LinearNormalizer()

        # action
        normalizer['action'] = SingleFieldLinearNormalizer.create_fit(
            self.replay_buffer['action'])
        
        # obs
        for key in self.lowdim_keys:
            normalizer[key] = SingleFieldLinearNormalizer.create_fit(
                self.replay_buffer[key])
        
        # image
        for key in self.rgb_keys:
            normalizer[key] = get_image_range_normalizer()
        return normalizer

    def get_all_actions(self) -> torch.Tensor:
        return torch.from_numpy(self.replay_buffer['action'])

    def __len__(self):
        return len(self.sampler)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        threadpool_limits(1)
        data = self.sampler.sample_sequence(idx)

        # to save RAM, only return first n_obs_steps of OBS
        # since the rest will be discarded anyway.
        # when self.n_obs_steps is None
        # this slice does nothing (takes all)
        T_slice = slice(self.n_obs_steps)

        obs_dict = dict()
        for key in self.rgb_keys:
            # move channel last to channel first
            # T,H,W,C
            # convert uint8 image to float32
            obs_dict[key] = np.moveaxis(data[key][T_slice], -1, 1
                ).astype(np.float32) / 255.
            # T,C,H,W
            # save ram
            del data[key]
        for key in self.lowdim_keys:
            obs_dict[key] = data[key][T_slice].astype(np.float32)
            # save ram
            del data[key]
        
        action = data['action'].astype(np.float32)
        # handle latency by dropping first n_latency_steps action
        # observations are already taken care of by T_slice
        if self.n_latency_steps > 0:
            action = action[self.n_latency_steps:]

        torch_data = {
            'obs': dict_apply(obs_dict, torch.from_numpy),
            'action': torch.from_numpy(action)
        }
        return torch_data

def zarr_resize_index_last_dim(zarr_arr, idxs):
    actions = zarr_arr[:]
    actions = actions[...,idxs]
    zarr_arr.resize(zarr_arr.shape[:-1] + (len(idxs),))
    zarr_arr[:] = actions
    return zarr_arr

def _get_replay_buffer(dataset_path, shape_meta, store):
    """
    Load and process replay buffer for ARX5 dataset.
    
    Unlike real_pusht, ARX5 data is already in zarr format from collect_data.py,
    but we still need to verify and potentially resize images to match shape_meta.
    """
    # Parse shape meta
    rgb_keys = list()
    lowdim_keys = list()
    out_resolutions = dict()
    lowdim_shapes = dict()
    obs_shape_meta = shape_meta['obs']
    for key, attr in obs_shape_meta.items():
        type_ = attr.get('type', 'low_dim')
        shape = tuple(attr.get('shape'))
        if type_ == 'rgb':
            rgb_keys.append(key)
            c, h, w = shape
            out_resolutions[key] = (w, h)
        elif type_ == 'low_dim':
            lowdim_keys.append(key)
            lowdim_shapes[key] = tuple(shape)
            if 'pose' in key:
                assert tuple(shape) in [(2,),(6,)]
    
    action_shape = tuple(shape_meta['action']['shape'])
    assert action_shape == (7,), f"ARX5 should have 7D action space, got {action_shape}"
    
    # # Load replay buffer from zarr
    # cv2.setNumThreads(1)
    # with threadpool_limits(1):
    #     replay_buffer = real_data_to_replay_buffer(
    #         dataset_path=dataset_path,
    #         out_store=store,
    #         out_resolutions=out_resolutions,
    #         lowdim_keys=lowdim_keys + ['action'],
    #         image_keys=rgb_keys
    #     )
    
    # # Check and resize images if necessary
    # for key in rgb_keys:
    #     if key not in replay_buffer:
    #         print(f"Warning: {key} not found in replay buffer")
    #         continue
            
    #     images = replay_buffer[key]
    #     current_shape = images.shape  # (N, H, W, C)
    #     target_w, target_h = out_resolutions[key]
        
    #     # Check if resize is needed
    #     if current_shape[1] != target_h or current_shape[2] != target_w:
    #         print(f"Resizing {key} from ({current_shape[1]}, {current_shape[2]}) to ({target_h}, {target_w})")
    #         # Create new array with target shape
    #         n_frames = current_shape[0]
    #         n_channels = current_shape[3]
    #         resized_images = np.zeros((n_frames, target_h, target_w, n_channels), dtype=images.dtype)
            
    #         # Resize each frame
    #         for i in range(n_frames):
    #             resized_images[i] = cv2.resize(
    #                 images[i], 
    #                 (target_w, target_h), 
    #                 interpolation=cv2.INTER_AREA
    #             )
            
    #         # Replace in replay buffer
    #         replay_buffer[key].resize(resized_images.shape)
    #         replay_buffer[key][:] = resized_images
    
    # # ARX5 uses 7D action space [x, y, z, rx, ry, rz, gripper]
    # # No dimension reduction needed unlike PushT which only uses (2,) or (6,)
    
    # return replay_buffer
    
    # load data
    #cv2.setNumThreads(1)
    #with threadpool_limits(1):
    #    replay_buffer = real_data_to_replay_buffer(
    #        dataset_path=dataset_path,
    #        out_store=store,
    #        out_resolutions=out_resolutions,
    #        lowdim_keys=lowdim_keys + ['action'],
    #        image_keys=rgb_keys
    #    )
        
    replay_buffer = ReplayBuffer.copy_from_path(
        zarr_path=dataset_path,
        store=store
    )

    # transform lowdim dimensions for x,y motion form
    if action_shape == (2,):
        # 2D action space, only controls X and Y
        zarr_arr = replay_buffer['action']
        zarr_resize_index_last_dim(zarr_arr, idxs=[0,1])
    
    for key, shape in lowdim_shapes.items():
        if 'pose' in key and shape == (2,):
            # only take X and Y
            zarr_arr = replay_buffer[key]
            zarr_resize_index_last_dim(zarr_arr, idxs=[0,1])

    return replay_buffer


def test_dataset():
    """Test function to verify dataset loading."""
    import zarr
    
    # Create a small test dataset
    test_path = '/tmp/test_arx5_dataset'
    os.makedirs(test_path, exist_ok=True)
    
    # Create mock replay buffer
    zarr_path = os.path.join(test_path, 'replay_buffer.zarr')
    root = zarr.open(zarr_path, mode='w')
    
    # Create mock data
    n_steps = 100
    root.create_dataset('camera0_rgb', data=np.random.randint(0, 255, (n_steps, 224, 224, 3), dtype=np.uint8))
    root.create_dataset('camera1_rgb', data=np.random.randint(0, 255, (n_steps, 224, 224, 3), dtype=np.uint8))
    root.create_dataset('camera2_rgb', data=np.random.randint(0, 255, (n_steps, 224, 224, 3), dtype=np.uint8))
    root.create_dataset('robot0_eef_pos', data=np.random.randn(n_steps, 3).astype(np.float32))
    root.create_dataset('robot0_eef_rot_axis_angle', data=np.random.randn(n_steps, 3).astype(np.float32))
    root.create_dataset('robot0_gripper_width', data=np.random.rand(n_steps, 1).astype(np.float32))
    root.create_dataset('action', data=np.random.randn(n_steps, 7).astype(np.float32))
    root.create_dataset('timestamp', data=np.arange(n_steps, dtype=np.float64))
    
    # Create episode ends
    meta = root.create_group('meta')
    meta.create_dataset('episode_ends', data=np.array([50, 100]))
    
    print(f"Created test dataset at {zarr_path}")
    
    # Test loading
    shape_meta = {
        'obs': {
            'camera0_rgb': {'shape': [3, 224, 224], 'type': 'rgb'},
            'camera1_rgb': {'shape': [3, 224, 224], 'type': 'rgb'},
            'camera2_rgb': {'shape': [3, 224, 224], 'type': 'rgb'},
            'robot0_eef_pos': {'shape': [3], 'type': 'low_dim'},
            'robot0_eef_rot_axis_angle': {'shape': [3], 'type': 'low_dim'},
            'robot0_gripper_width': {'shape': [1], 'type': 'low_dim'},
        },
        'action': {'shape': [7]}
    }
    
    dataset = Arx5ImageDataset(
        shape_meta=shape_meta,
        dataset_path=zarr_path,
        horizon=16,
        pad_before=1,
        pad_after=7,
        n_obs_steps=2,
    )
    
    print(f"Dataset length: {len(dataset)}")
    
    # Test getting an item
    sample = dataset[0]
    print(f"Sample keys: {sample.keys()}")
    print(f"Obs keys: {sample['obs'].keys()}")
    print(f"Action shape: {sample['action'].shape}")
    
    for key, val in sample['obs'].items():
        print(f"  {key}: {val.shape}")


if __name__ == '__main__':
    test_dataset()

