"""
ARX5 Policy Inference Server - Modified from detached_policy_inference.py

This is an adapted version for ARX5 robot, removing UMI-specific dependencies.
"""
from email.mime import message
import sys
import os
import time
import click
import numpy as np
import torch
import dill
import hydra
import zmq
from omegaconf import OmegaConf
import traceback

# Add diffusion_policy to path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIFFUSION_POLICY_DIR = os.path.join(ROOT_DIR, 'diffusion_policy')
if DIFFUSION_POLICY_DIR not in sys.path:
    sys.path.insert(0, DIFFUSION_POLICY_DIR)

from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.common.pytorch_util import dict_apply

# Register eval resolver
OmegaConf.register_new_resolver("eval", eval, replace=True)


def echo_exception():
    exc_type, exc_value, exc_traceback = sys.exc_info()
    tb_lines = traceback.format_exception(exc_type, exc_value, exc_traceback)
    return "".join(tb_lines)


class PolicyInferenceNode:
    def __init__(self, ckpt_path: str, ip: str, port: int, device: str):
        self.ckpt_path = ckpt_path
        if not self.ckpt_path.endswith('.ckpt'):
            self.ckpt_path = os.path.join(self.ckpt_path, 'checkpoints', 'latest.ckpt')
        
        payload = torch.load(open(self.ckpt_path, 'rb'), map_location='cpu', pickle_module=dill)
        self.cfg = payload['cfg']
        
        # Export cfg to yaml
        cfg_path = self.ckpt_path.replace('.ckpt', '.yaml')
        with open(cfg_path, 'w') as f:
            f.write(OmegaConf.to_yaml(self.cfg))
            print(f"Exported config to {cfg_path}")
        
        print(f"Loading configure: {self.cfg.name}")
        print(f"  - workspace: {self.cfg._target_}")
        print(f"  - policy: {self.cfg.policy._target_}")
        if hasattr(self.cfg.policy, 'obs_encoder'):
            print(f"  - model_name: {self.cfg.policy.obs_encoder.model_name}")
        
        # Create workspace and load model
        cls = hydra.utils.get_class(self.cfg._target_)
        self.workspace = cls(self.cfg)
        self.workspace: BaseWorkspace
        self.workspace.load_payload(payload, exclude_keys=None, include_keys=None)

        self.policy: BaseImagePolicy = self.workspace.model
        if self.cfg.training.use_ema:
            self.policy = self.workspace.ema_model
            print("Using EMA model")
        
        # Set inference parameters
        if hasattr(self.policy, 'num_inference_steps'):
            self.policy.num_inference_steps = 8
        
        # ARX5 doesn't need pose representation conversion
        # Action is directly in format [x, y, z, rx, ry, rz, gripper]
        
        self.device = torch.device(device)
        self.policy.eval().to(self.device)
        self.policy.reset()
        self.ip = ip
        self.port = port
        
        print(f"Policy loaded successfully")
        print(f"  - n_obs_steps: {self.cfg.n_obs_steps}")
        print(f"  - n_action_steps: {self.cfg.n_action_steps}")
        print(f"  - horizon: {self.cfg.horizon}")

    def predict_action(self, obs_dict_np: dict):
        """
        Predict action from observations.
        
        For ARX5, no additional processing is needed:
        - Input: observation dict with camera images and robot state
        - Output: action array of shape (horizon, 7) where 7 = [x, y, z, rx, ry, rz, gripper]
        """
        with torch.no_grad():
            obs_dict = dict_apply(obs_dict_np, 
                lambda x: torch.from_numpy(x).unsqueeze(0).to(self.device))
            result = self.policy.predict_action(obs_dict)
            
            # For ARX5, directly use the action prediction
            # No need for get_real_umi_action conversion
            action = result['action'][0].detach().to('cpu').numpy()
            action_pred = result['action_pred'][0].detach().to('cpu').numpy()
            
            del result
            del obs_dict
        # Return dict with action and action_pred
        ret = {
            'action': action,
            'action_pred': action_pred
        }
        return ret
    
    def run_node(self):
        context = zmq.Context()
        socket = context.socket(zmq.REP)
        socket.bind(f"tcp://{self.ip}:{self.port}")
        print(f"PolicyInferenceNode is listening on {self.ip}:{self.port}")
        print("Waiting for requests...")
        
        while True:
            obs_dict_np = socket.recv_pyobj()
            try:
                start_time = time.monotonic()
                # action = self.predict_action(obs_dict_np)
                result = self.predict_action(obs_dict_np)
                action = result
                inference_time = time.monotonic() - start_time
                # print(f'Inference time: {inference_time:.3f} s, Action shape: {action.shape}')
                print(f'Inference time: {inference_time:.3f} s, Action shape: {result["action"].shape}')
            except Exception as e:
                err_str = echo_exception()
                print(f'Error: {err_str}')
                action = err_str
            
            send_start_time = time.monotonic()
            socket.send_pyobj(action)
            send_time = time.monotonic() - send_start_time
            print(f'Send time: {send_time:.3f} s')
    

@click.command()
@click.option('--input', '-i', required=True, help='Path to checkpoint')
@click.option('--ip', default="0.0.0.0", help='IP address to bind to')
@click.option('--port', default=8766, help="Port to listen on")
@click.option('--device', default="cuda", help="Device to run on")
def main(input, ip, port, device):
    node = PolicyInferenceNode(input, ip, port, device)
    node.run_node()
                

if __name__ == '__main__':
    main()
