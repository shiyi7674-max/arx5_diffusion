"""
Policy Evaluation Script for ARX5 Robot

This script allows human teleop control and policy deployment evaluation
for the ARX5 robot arm with diffusion policy.

Usage:
    # First, start the policy inference server in a separate terminal:
    python detached_policy_inference_arx5.py -i <checkpoint_path> --port 8766
    
    # Then run this evaluation script:
    python eval_arx5.py -i <checkpoint_path> -o <output_dir> --robot_ip 127.0.0.1 --robot_port 8765

Controls:
    Human in control mode:
        - SpaceMouse: Control robot movement
        - Left button: Open gripper
        - Right button: Close gripper
        - Both buttons: Reset to home
        - Press 'C': Hand control to policy
        - Press 'Q': Quit
    
    Policy in control mode:
        - Press 'S': Stop policy and take back control
"""

import os
import sys
import time
import pathlib
import json
import threading
from multiprocessing.managers import SharedMemoryManager
import click
import cv2
import numpy as np
import scipy.spatial.transform as st
import zmq
import torch
import dill
import hydra
from omegaconf import OmegaConf
from datetime import datetime

# # Add current directory to path for diffusion_policy imports
# ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
# if ROOT_DIR not in sys.path:
#     sys.path.insert(0, ROOT_DIR)

from diffusion_policy.common.precise_sleep import precise_wait
from diffusion_policy.common.cv2_util import get_image_transform
from diffusion_policy.real_world.keystroke_counter import KeystrokeCounter, Key, KeyCode
from diffusion_policy.real_world.arx5_real_env import Arx5RealEnv
from diffusion_policy.real_world.spacemouse_shared_memory import Spacemouse
from diffusion_policy.real_world.real_inference_util import (
    get_real_obs_resolution,
    get_real_obs_dict
)
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.model.common.rotation_transformer import RotationTransformer

# Register eval resolver
OmegaConf.register_new_resolver("eval", eval, replace=True)


# Removed get_obs_dict_for_policy function - now using get_real_obs_dict from real_inference_util

class TrajectoryLogger:
    """Log policy action commands and high-frequency robot feedback trajectory."""
    def __init__(self, output_dir, method_name='dp', frequency=100):
        self.output_dir = output_dir
        self.method_name = method_name
        self.episode_data = None
        self.frequency = frequency

        self.feedback_thread = None
        self.feedback_running = False
        self.feedback_lock = threading.Lock()
        self.get_feedback_func = None

        self.episode_id = self._get_next_episode_id()

    def _get_next_episode_id(self):
        traj_dir = os.path.join(self.output_dir, 'trajectories')
        if not os.path.exists(traj_dir):
            return 0

        import re
        pattern = re.compile(rf'{self.method_name}_episode_(\d+)\.json')
        max_id = -1
        for filename in os.listdir(traj_dir):
            match = pattern.match(filename)
            if match:
                max_id = max(max_id, int(match.group(1)))
        return max_id + 1

    def start_episode(self):
        print(f"[TrajectoryLogger] Starting episode {self.episode_id} ({self.method_name})")
        self.episode_data = {
            'method': self.method_name,
            'episode_id': self.episode_id,
            'start_time': datetime.now().isoformat(),
            'frequency': self.frequency,
            'actions': [],
            'feedback': [],
        }

    def start_feedback_sampling(self, get_feedback_func, frequency=None):
        if frequency is not None:
            self.frequency = frequency
        self.get_feedback_func = get_feedback_func
        self.feedback_running = True
        self.feedback_thread = threading.Thread(target=self._feedback_loop, daemon=True)
        self.feedback_thread.start()
        print(f"[TrajectoryLogger] Started feedback sampling thread @ {self.frequency}Hz")

    def stop_feedback_sampling(self):
        self.feedback_running = False
        if self.feedback_thread is not None:
            self.feedback_thread.join(timeout=1.0)
            self.feedback_thread = None
            print("[TrajectoryLogger] Stopped feedback sampling thread")

    def _feedback_loop(self):
        dt = 1.0 / self.frequency
        next_sample_time = time.monotonic()
        while self.feedback_running:
            current_time = time.monotonic()
            if current_time < next_sample_time:
                time.sleep(next_sample_time - current_time)

            if self.episode_data is not None and self.get_feedback_func is not None:
                try:
                    feedback_pose = self.get_feedback_func()
                    with self.feedback_lock:
                        self.episode_data['feedback'].append({
                            'timestamp': time.time(),
                            'pose': feedback_pose.tolist() if hasattr(feedback_pose, 'tolist') else feedback_pose,
                        })
                except Exception:
                    pass

            next_sample_time += dt
            if next_sample_time < time.monotonic():
                next_sample_time = time.monotonic() + dt

    def log_actions(self, iter_idx, timestamp, raw_actions, commands, obs_pose, action_pred=None):
            if self.episode_data is None:
                return
            with self.feedback_lock:
                action_data = {
                    'iter_idx': int(iter_idx),
                    'timestamp': float(timestamp),
                    'obs_pose': obs_pose.tolist() if hasattr(obs_pose, 'tolist') else obs_pose,
                    'raw_actions': raw_actions.tolist() if hasattr(raw_actions, 'tolist') else raw_actions,
                    'commands': commands.tolist() if hasattr(commands, 'tolist') else commands,
                }
                if action_pred is not None:
                    action_data['action_pred'] = action_pred.tolist() if hasattr(action_pred, 'tolist') else action_pred
                self.episode_data['actions'].append(action_data)

    def end_episode(self):
        self.stop_feedback_sampling()
        if self.episode_data is None:
            return

        with self.feedback_lock:
            self.episode_data['end_time'] = datetime.now().isoformat()
            self.episode_data['total_actions'] = len(self.episode_data['actions'])
            self.episode_data['total_feedback'] = len(self.episode_data['feedback'])

            traj_dir = os.path.join(self.output_dir, 'trajectories')
            os.makedirs(traj_dir, exist_ok=True)
            filepath = os.path.join(traj_dir, f"{self.method_name}_episode_{self.episode_id}.json")
            with open(filepath, 'w') as f:
                json.dump(self.episode_data, f, indent=2)

            print(f"[TrajectoryLogger] Saved trajectory to {filepath}")
            print(f"  Action records: {self.episode_data['total_actions']}")
            print(f"  Feedback records: {self.episode_data['total_feedback']} ({self.frequency}Hz)")

            self.episode_id += 1
            self.episode_data = None

    def drop_episode(self):
        self.stop_feedback_sampling()
        with self.feedback_lock:
            self.episode_data = None

@click.command()
@click.option('--input', '-i', required=True, 
              help='Path to checkpoint (used to extract config)')
@click.option('--output', '-o', required=True, 
              help='Directory to save evaluation recordings')
@click.option('--robot_ip', '-ri', default='127.0.0.1', 
              help='Robot ZMQ server IP address')
@click.option('--robot_port', '-rp', default=8765, type=int, 
              help='Robot ZMQ server port')
@click.option('--policy_ip', default='localhost',
              help='IP address of policy inference server')
@click.option('--policy_port', default=8766, type=int,
              help='Port of policy inference server')
@click.option('--vis_camera_idx', default=0, type=int, 
              help='Which camera to visualize')
@click.option('--frequency', '-f', default=20, type=float, 
              help='Control frequency in Hz')
@click.option('--steps_per_inference', '-si', default=6, type=int,
              help='Number of action steps per inference')
@click.option('--max_duration', '-md', default=120, type=float,
              help='Maximum episode duration in seconds')
@click.option('--command_latency', '-cl', default=0.01, type=float,
              help='Command latency in seconds')
@click.option('--pos_speed', default=0.25, type=float, 
              help='Position speed multiplier for teleop')
@click.option('--ori_speed', default=0.6, type=float, 
              help='Orientation speed multiplier for teleop')
@click.option('--camera_paths', '-c', default=None, multiple=True,
              help='V4L camera device paths')
def main(
    input: str,
    output: str,
    robot_ip: str,
    robot_port: int,
    policy_ip: str,
    policy_port: int,
    vis_camera_idx: int,
    frequency: float,
    steps_per_inference: int,
    max_duration: float,
    command_latency: float,
    pos_speed: float,
    ori_speed: float,
    camera_paths: tuple,
):
    # Load checkpoint to get configuration
    ckpt_path = input
    if not ckpt_path.endswith('.ckpt'):
        ckpt_path = os.path.join(ckpt_path, 'checkpoints', 'latest.ckpt')
    
    print(f"Loading config from checkpoint: {ckpt_path}")
    payload = torch.load(open(ckpt_path, 'rb'), pickle_module=dill)
    cfg = payload['cfg']
    
    print(f"Config loaded:")
    print(f"  - Workspace: {cfg._target_}")
    print(f"  - Policy: {cfg.policy._target_}")
    print(f"  - Task: {cfg.task_name}")
    print(f"  - n_obs_steps: {cfg.n_obs_steps}")
    print(f"  - n_action_steps: {cfg.n_action_steps}")
    print(f"  - horizon: {cfg.horizon}")
    
    dt = 1 / frequency
    cam_paths = list(camera_paths) if camera_paths else None
    
    # Get observation resolution from config
    obs_res = get_real_obs_resolution(cfg.task.shape_meta)
    n_obs_steps = cfg.n_obs_steps
    
    # Check if rotation_6d is used and create transformer
    obs_rotation_transformer = None
    action_shape = cfg.task.shape_meta.action.shape
    if action_shape == [10]:
        print("Detected rotation_6d representation for observations")
        obs_rotation_transformer = RotationTransformer(
            from_rep='axis_angle', to_rep='rotation_6d')
    
    
    # Connect to policy inference server
    print(f"\nConnecting to policy server at {policy_ip}:{policy_port}")
    context = zmq.Context()
    socket = context.socket(zmq.REQ)
    socket.connect(f"tcp://{policy_ip}:{policy_port}")
    
    with SharedMemoryManager() as shm_manager:
        with KeystrokeCounter() as key_counter, \
             Spacemouse(shm_manager=shm_manager) as sm, \
             Arx5RealEnv(
                 output_dir=output,
                 robot_ip=robot_ip,
                 robot_port=robot_port,
                 frequency=frequency,
                 n_obs_steps=n_obs_steps,
                 obs_image_resolution=obs_res,
                 obs_float32=True,
                 camera_serial_numbers=cam_paths,
                 enable_multi_cam_vis=False,
                 record_raw_video=True,
                 thread_per_video=3,
                 video_crf=21,
                 shm_manager=shm_manager
             ) as env:
            
            cv2.setNumThreads(2)
            
            # Print configuration
            print("=" * 50)
            print("ARX5 Policy Evaluation Configuration")
            print("=" * 50)
            print(f"Frequency: {frequency} Hz")
            print(f"Steps per inference: {steps_per_inference}")
            print(f"Observation steps: {n_obs_steps}")
            print(f"Max duration: {max_duration}s")
            print(f"Policy server: {policy_ip}:{policy_port}")
            print(f"Robot server: {robot_ip}:{robot_port}")
            print("=" * 50)
            
            print("Waiting for cameras...")
            time.sleep(1.0)
            
            # Define the target initial pose (fixed)
            target_pose_6d = np.array([0.2976, 0.0, 0.1379, 0.0, 1.20, 0.0])
            
            # Warm up policy inference
            print("Warming up policy inference...")
            obs = env.get_obs()
            obs_dict_np = get_real_obs_dict(
                env_obs=obs, shape_meta=cfg.task.shape_meta)
            socket.send_pyobj(obs_dict_np)
            response = socket.recv_pyobj()
            
            if isinstance(response, str):
                print(f"Policy inference error: {response}")
                return
            
            # Handle new dict format or backward compatible array format
            if isinstance(response, dict):
                action_shape = response['action'].shape
                action_pred_shape = response.get('action_pred', np.array([])).shape if 'action_pred' in response else None
                print(f"Policy warm-up complete. Action shape: {action_shape}")
                if action_pred_shape is not None:
                    print(f"  Action_pred shape: {action_pred_shape}")
            else:
                print(f"Policy warm-up complete. Action shape: {response.shape}")
                
            print("Ready!")
            print("\nControls:")
            print("  Human mode: SpaceMouse to move, 'C' to start policy")
            print("  Policy mode: 'S' to stop policy")
            print("  'Q' to quit")
            
            while True:
                # ========= Human Control Loop ==========
                print("\n=== Human in control ===")
                
                robot_state = env.get_robot_state()
                target_pose = robot_state['ActualTCPPose'].copy()
                target_gripper_pos = robot_state['gripper_position']
                
                prev_button_left = False
                prev_button_right = False
                
                t_start = time.monotonic()
                iter_idx = 0
                target_gripper_pos = 0.0
                
                while True:
                    # Timing
                    t_cycle_end = t_start + (iter_idx + 1) * dt
                    t_sample = t_cycle_end - command_latency
                    t_command_target = t_cycle_end + dt
                    
                    # Get observation
                    obs = env.get_obs()
                    
                    # Visualize
                    vis_key = f'camera_{vis_camera_idx}'
                    if vis_key in obs:
                        vis_img = obs[vis_key][-1].copy()
                        if vis_img.dtype == np.float32:
                            vis_img = (vis_img * 255).astype(np.uint8)
                        vis_img = vis_img[..., ::-1]
                        # Ensure array is contiguous for OpenCV
                        vis_img = np.ascontiguousarray(vis_img)
                    else:
                        vis_img = np.zeros((224, 224, 3), dtype=np.uint8)
                    
                    episode_id = env.replay_buffer.n_episodes
                    cv2.putText(vis_img, f'Episode: {episode_id} [HUMAN]', (10, 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    cv2.imshow('ARX5 Evaluation', vis_img)
                    cv2.pollKey()
                    
                    # Handle key presses
                    press_events = key_counter.get_press_events()
                    start_policy = False
                    
                    for key_stroke in press_events:
                        if key_stroke == KeyCode(char='q'):
                            print("Exiting...")
                            return
                        elif key_stroke == KeyCode(char='t'):
                            # Move to target initial pose from current position
                            print("Moving to target initial pose...")
                            initial_action = np.zeros(7)
                            # initial_action[:6] = target_pose_6d
                            initial_action[:3] = target_pose_6d[:3]
                            initial_action[3:6] = np.array([-2.0, 2.0, -0.4]) # towel
                            # initial_action[3:6] = np.array([-1.73, 1.73, -0.781]) # headset
                            initial_action[6] = 0.08
                            # Send command with 2 second delay for smooth interpolation
                            env.exec_actions(
                                actions=[initial_action],
                                timestamps=[t_command_target + 2.0 - time.monotonic() + time.time()],
                            )
                            time.sleep(2.5)  # Wait for movement to complete
                            # Update target_pose from actual robot state
                            robot_state = env.get_robot_state()
                            target_pose = robot_state['ActualTCPPose'].copy()
                            target_gripper_pos = robot_state['gripper_position']
                            # Reset timing
                            key_counter.clear()
                            print('Target initial pose reached!')
                        elif key_stroke == KeyCode(char='c'):
                            start_policy = True
                        elif key_stroke == Key.backspace:
                            if click.confirm('Drop last episode?'):
                                env.drop_episode()
                                key_counter.clear()
                    
                    if start_policy:
                        break
                    
                    precise_wait(t_sample)
                    
                    # SpaceMouse input
                    sm_state = sm.get_motion_state_transformed()
                    button_left = sm.is_button_pressed(0)
                    button_right = sm.is_button_pressed(1)
                    
                    # Reset if both buttons pressed
                    if button_left and button_right:
                        print("Resetting to home...")
                        env.reset_to_home()
                        # time.sleep(0.5)
                        robot_state = env.get_robot_state()
                        target_pose = robot_state['ActualTCPPose'].copy()
                        target_gripper_pos = 0.0
                        # prev_button_left = False
                        # prev_button_right = False
                        iter_idx += 1
                        continue
                    
                    # Gripper control (edge-triggered)
                    if button_left and not prev_button_left:
                        # target_gripper_pos = 1.0  # Open
                        gripper_cmd = 1
                    elif button_right and not prev_button_right:
                        # target_gripper_pos = 0.0  # Close
                        gripper_cmd = -1
                    else:
                        gripper_cmd = 0
                    
                    # prev_button_left = button_left
                    # prev_button_right = button_right
                    # Update gripper position continuously
                    target_gripper_pos += gripper_cmd * 0.1 * dt 
                    # Clamp gripper position to valid range
                    target_gripper_pos = max(0.0, min(0.08, target_gripper_pos))
                    
                    # Position/orientation update
                    dpos = sm_state[:3] * (pos_speed * dt)
                    drot_xyz = sm_state[3:] * (ori_speed * dt)
                    
                    target_pose[:3] += dpos
                    drot = st.Rotation.from_euler('xyz', drot_xyz)
                    target_pose[3:] = (drot * st.Rotation.from_rotvec(target_pose[3:])).as_rotvec()
                    
                    # Execute action
                    action = np.zeros(7)
                    action[:6] = target_pose
                    action[6] = target_gripper_pos
                    
                    env.exec_actions(
                        actions=[action],
                        timestamps=[t_command_target - time.monotonic() + time.time()],
                        compensate_latency=False
                    )
                    
                    precise_wait(t_cycle_end)
                    iter_idx += 1
                
                # ========= Policy Control Loop ==========
                traj_logger = None
                episode_closed = True
                try:
                    print("\n=== Policy in control ===")
                    
                    # CFG: Reset future_cond state at start of new policy episode
                    # This ensures the first prediction uses unconditional branch
                    print("Resetting CFG future_cond state...")
                    socket.send_pyobj('reset')
                    reset_response = socket.recv_pyobj()
                    if reset_response != 'ok':
                        print(f"Warning: Reset response: {reset_response}")
                    
                    # Start episode
                    start_delay = 1.0
                    eval_t_start = time.time() + start_delay
                    t_start = time.monotonic() + start_delay
                    env.start_episode(eval_t_start)
                    
                    # Trajectory logging
                    traj_logger = TrajectoryLogger(output_dir=output, method_name='cfg', frequency=200)
                    traj_logger.start_episode()
                    
                    def get_feedback_pose():
                        feedback_state = env.get_robot_state()
                        return np.array(feedback_state['ActualTCPPose'])

                    traj_logger.start_feedback_sampling(get_feedback_pose, frequency=200)
                    episode_closed = False
                    
                    # Wait for frame alignment (reduces latency)
                    frame_latency = 1 / 30
                    precise_wait(eval_t_start - frame_latency, time_func=time.time)
                    print("Policy started!")
                    
                    iter_idx = 0
                    
                    while True:
                        # Calculate timing
                        t_cycle_end = t_start + (iter_idx + steps_per_inference) * dt
                        
                        # Get observation
                        print('get_obs')
                        obs = env.get_obs()
                        obs_timestamps = obs['timestamp']
                        print(f'Obs latency {time.time() - obs_timestamps[-1]:.3f}s')
                        
                        # Run inference via ZMQ
                        s = time.time()
                        obs_dict_np = get_real_obs_dict(
                            env_obs=obs, shape_meta=cfg.task.shape_meta)
                        socket.send_pyobj(obs_dict_np)
                        # action = socket.recv_pyobj()
                        response = socket.recv_pyobj()
                        inference_time = time.time() - s
                        
                        if isinstance(response, str):
                            print(f"Inference error: {response}")
                            env.end_episode()
                            traj_logger.end_episode()
                            episode_closed = True
                            break
                        
                        # Extract action and action_pred from response
                        if isinstance(response, dict):
                            action = response['action']
                            action_pred = response.get('action_pred', None)
                        else:
                            # Backward compatibility
                            action = response
                            action_pred = None
                        
                        print(f'Inference latency: {inference_time:.3f}s')
                        print(f'Action shape: {action.shape}')
                        
                        if action_pred is not None:
                            print(f'Action_pred shape: {action_pred.shape}')
                        
                        # Convert policy action to env actions
                        # Action is already in the correct format: [x, y, z, rx, ry, rz, gripper]
                        this_target_actions = action
                        
                        # Deal with timing
                        # The same step actions are always the target for the next n steps
                        action_timestamps = (np.arange(len(action), dtype=np.float64)
                                           ) * dt + obs_timestamps[-1]
                        
                        action_exec_latency = 0.01
                        curr_time = time.time()
                        is_new = action_timestamps > (curr_time + action_exec_latency)
                        
                        if np.sum(is_new) == 0:
                            # Exceeded time budget, still do something
                            this_target_actions = this_target_actions[[-1]]
                            # Schedule on next available step
                            next_step_idx = int(np.ceil((curr_time - eval_t_start) / dt))
                            action_timestamp = eval_t_start + (next_step_idx) * dt
                            print(f'Over budget, scheduling at +{action_timestamp - curr_time:.3f}s')
                            action_timestamps = np.array([action_timestamp])
                        else:
                            this_target_actions = this_target_actions[is_new]
                            action_timestamps = action_timestamps[is_new]
                        
                        # Use latest end-effector pose from observation as action base
                        obs_pose = np.concatenate([
                            obs['robot0_eef_pos'][-1],
                            obs['robot0_eef_rot_axis_angle'][-1]
                        ])

                        traj_logger.log_actions(
                            iter_idx=iter_idx,
                            timestamp=float(curr_time),
                            raw_actions=action,
                            commands=this_target_actions,
                            obs_pose=obs_pose,
                            action_pred=action_pred
                        )
                        
                        # Execute actions
                        env.exec_actions(
                            actions=this_target_actions,
                            timestamps=action_timestamps,
                        )
                        print(f"Submitted {len(this_target_actions)} steps of actions.")
                        
                        # Visualize
                        vis_key = f'camera_{vis_camera_idx}'
                        if vis_key in obs:
                            vis_img = obs[vis_key][-1].copy()
                            if vis_img.dtype == np.float32:
                                vis_img = (vis_img * 255).astype(np.uint8)
                            vis_img = vis_img[..., ::-1]
                            # Ensure array is contiguous for OpenCV
                            vis_img = np.ascontiguousarray(vis_img)
                        else:
                            vis_img = np.zeros((224, 224, 3), dtype=np.uint8)
                        
                        episode_id = env.replay_buffer.n_episodes
                        elapsed = time.time() - eval_t_start
                        text = f'Episode: {episode_id}, Time: {elapsed:.1f}s'
                        cv2.putText(
                            vis_img, 
                            text, 
                            (10, 30),
                            fontFace=cv2.FONT_HERSHEY_SIMPLEX, 
                            fontScale=1, 
                            thickness=2,
                            color=(255, 255, 255)
                        )
                        cv2.imshow('ARX5 Evaluation', vis_img)
                        
                        key_stroke = cv2.pollKey()
                        if key_stroke == ord('s'):
                            # Stop episode and hand control back to human
                            env.end_episode()
                            print('Stopped.')
                            break
                        
                        # Check for timeout
                        if time.time() - eval_t_start > max_duration:
                            print('Terminated by timeout!')
                            env.end_episode()
                            break
                        
                        # Wait for execution
                        precise_wait(t_cycle_end - frame_latency)
                        iter_idx += steps_per_inference
                        
                except KeyboardInterrupt:
                    print("Interrupted!")
                    env.end_episode()
                    if traj_logger is not None:
                        traj_logger.end_episode()
                    episode_closed = True
                
                if not episode_closed and traj_logger is not None:
                    env.end_episode()
                    traj_logger.end_episode()
                
                print("Episode ended.")


if __name__ == '__main__':
    main()
