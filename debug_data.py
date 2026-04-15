#!/usr/bin/env python
"""Debug script to check data shapes"""
import os
os.environ['http_proxy'] = ''
os.environ['https_proxy'] = ''
os.environ['HTTP_PROXY'] = ''
os.environ['HTTPS_PROXY'] = ''

import hydra
from omegaconf import OmegaConf

@hydra.main(
    version_base=None,
    config_path="diffusion_policy/config", 
    config_name="train_diffusion_unet_arx5_workspace"
)
def main(cfg):
    import copy
    cfg = copy.deepcopy(cfg)
    
    # Register eval resolver
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    
    # Instantiate dataset  
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    
    print(f"Dataset length: {len(dataset)}")
    print(f"Dataset class: {type(dataset)}")
    
    # Get a sample
    sample = dataset[0]
    print(f"\n=== Sample Keys ===")
    print(f"Keys: {sample.keys()}")
    
    print(f"\n=== Observation Shapes ===")
    for key, val in sample['obs'].items():
        print(f"  {key}: {val.shape} (dtype: {val.dtype})")
    
    print(f"\n=== Action Shape ===")
    print(f"  action: {sample['action'].shape} (dtype: {sample['action'].dtype})")
    
    # Check dataloader
    from torch.utils.data import DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=2,
        num_workers=0,
        shuffle=False,
        pin_memory=False
    )
    
    print(f"\n=== Batch from DataLoader ===")
    batch = next(iter(dataloader))
    print(f"Batch keys: {batch.keys()}")
    
    print(f"\n=== Batched Observation Shapes ===")
    for key, val in batch['obs'].items():
        print(f"  {key}: {val.shape} (dtype: {val.dtype})")
    
    print(f"\n=== Batched Action Shape ===")
    print(f"  action: {batch['action'].shape} (dtype: {batch['action'].dtype})")
    
    # Check normalizer
    print(f"\n=== Checking Normalizer ===")
    from diffusion_policy.model.common.normalizer import LinearNormalizer
    normalizer = LinearNormalizer()
    
    # Fit normalizer
    print("Fitting normalizer...")
    normalizer.fit(dataset, last_n_dims=1, mode='limits')
    
    print(f"\nNormalizer params keys: {normalizer.params_dict.keys()}")
    for key, params in normalizer.params_dict.items():
        if 'scale' in params:
            print(f"  {key} scale shape: {params['scale'].shape}")
            print(f"  {key} offset shape: {params['offset'].shape}")

if __name__ == '__main__':
    main()
