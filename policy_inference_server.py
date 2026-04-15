"""
Policy Inference Server for ARX5 Diffusion Policy Deployment

This server loads a trained diffusion policy checkpoint and provides
inference over ZMQ for real-time robot control.

Usage:
    python policy_inference_server.py -c <checkpoint_path> -p <port>
"""

import os
import sys

# Add diffusion_policy to path for importing the trained models
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIFFUSION_POLICY_DIR = os.path.join(ROOT_DIR, 'diffusion_policy')
if DIFFUSION_POLICY_DIR not in sys.path:
    sys.path.insert(0, DIFFUSION_POLICY_DIR)

import time
import click
import numpy as np
import torch
import dill
import hydra
import zmq
from omegaconf import OmegaConf

from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.policy.base_image_policy import BaseImagePolicy

# Register eval resolver for OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)


class PolicyInferenceServer:
    """
    ZMQ server that provides policy inference for robot control.
    
    Receives observation dictionaries over ZMQ, runs inference,
    and returns action sequences.
    """
    
    def __init__(
        self,
        checkpoint_path: str,
        device: str = 'cuda:0',
        num_inference_steps: int = 16,
    ):
        """
        Initialize the policy inference server.
        
        Args:
            checkpoint_path: Path to trained model checkpoint (.ckpt)
            device: Device to run inference on
            num_inference_steps: Number of DDIM inference steps
        """
        self.device = torch.device(device)
        
        # Load checkpoint
        print(f"Loading checkpoint from {checkpoint_path}")
        payload = torch.load(open(checkpoint_path, 'rb'), pickle_module=dill)
        
        # Get config and create workspace
        cfg = payload['cfg']
        cls = hydra.utils.get_class(cfg._target_)
        workspace = cls(cfg)
        workspace.load_payload(payload, exclude_keys=None, include_keys=None)
        
        # Extract policy
        if cfg.training.use_ema:
            policy = workspace.ema_model
        else:
            policy = workspace.model
        
        policy.eval().to(self.device)
        
        # Set inference parameters
        if hasattr(policy, 'num_inference_steps'):
            policy.num_inference_steps = num_inference_steps
        
        self.policy = policy
        self.cfg = cfg
        self.workspace = workspace
        
        print(f"Policy loaded successfully")
        print(f"  - Model type: {cfg.name}")
        print(f"  - n_obs_steps: {cfg.n_obs_steps}")
        print(f"  - n_action_steps: {cfg.n_action_steps}")
        print(f"  - horizon: {cfg.horizon}")
    
    def predict(self, obs_dict_np: dict) -> np.ndarray:
        """
        Run policy inference on observations.
        
        Args:
            obs_dict_np: Dictionary of numpy observation arrays
            
        Returns:
            Action sequence as numpy array
        """
        with torch.no_grad():
            # Convert to torch tensors with batch dimension
            obs_dict = dict_apply(
                obs_dict_np,
                lambda x: torch.from_numpy(x).unsqueeze(0).to(self.device)
            )
            
            # Run inference
            result = self.policy.predict_action(obs_dict)
            
            # Extract action and convert to numpy
            action = result['action'][0].detach().cpu().numpy()
            
            return action
    
    def serve(self, port: int = 8766):
        """
        Start the ZMQ server and handle requests.
        
        Args:
            port: Port to listen on
        """
        context = zmq.Context()
        socket = context.socket(zmq.REP)
        socket.bind(f"tcp://*:{port}")
        
        print(f"Policy inference server listening on port {port}")
        print("Press Ctrl+C to stop")
        
        try:
            while True:
                # Receive observation
                obs_dict_np = socket.recv_pyobj()
                
                try:
                    # Run inference
                    start_time = time.time()
                    action = self.predict(obs_dict_np)
                    inference_time = time.time() - start_time
                    
                    print(f"Inference completed in {inference_time:.3f}s, "
                          f"action shape: {action.shape}")
                    
                    # Send action back
                    socket.send_pyobj(action)
                    
                except Exception as e:
                    error_msg = f"Inference error: {str(e)}"
                    print(error_msg)
                    socket.send_pyobj(error_msg)
                    
        except KeyboardInterrupt:
            print("\nShutting down server...")
        finally:
            socket.close()
            context.term()


@click.command()
@click.option('--checkpoint', '-c', required=True, 
              help='Path to checkpoint file (.ckpt)')
@click.option('--port', '-p', default=8766, type=int,
              help='Port to listen on')
@click.option('--device', '-d', default='cuda:0',
              help='Device to run inference on')
@click.option('--num_inference_steps', '-n', default=16, type=int,
              help='Number of DDIM inference steps')
def main(checkpoint: str, port: int, device: str, num_inference_steps: int):
    """Start the policy inference server."""
    
    # Handle checkpoint path
    if not checkpoint.endswith('.ckpt'):
        # Assume it's a directory, look for latest.ckpt
        checkpoint = os.path.join(checkpoint, 'checkpoints', 'latest.ckpt')
    
    if not os.path.exists(checkpoint):
        print(f"Error: Checkpoint not found at {checkpoint}")
        sys.exit(1)
    
    # Create and start server
    server = PolicyInferenceServer(
        checkpoint_path=checkpoint,
        device=device,
        num_inference_steps=num_inference_steps,
    )
    
    server.serve(port=port)


if __name__ == '__main__':
    main()

