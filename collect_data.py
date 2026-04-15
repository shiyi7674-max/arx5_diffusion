"""
Data Collection Script for ARX5 Robot Arm using SpaceMouse

Usage:
    python collect_data.py -o <output_dir> --robot_ip 127.0.0.1 --robot_port 8765

Robot movement:
    Move your SpaceMouse to move the robot EEF.
    Press SpaceMouse left button to open gripper.
    Press SpaceMouse right button to close gripper.
    Press both buttons simultaneously to reset robot to home position.

Recording control:
    Click the opencv window (make sure it's in focus).
    Press "C" to start recording.
    Press "S" to stop recording.
    Press "Q" to exit program.
    Press "Backspace" to delete the previously recorded episode.
"""

import time
from multiprocessing.managers import SharedMemoryManager
import click
import cv2
import numpy as np
import scipy.spatial.transform as st
from diffusion_policy.real_world.arx5_real_env import Arx5RealEnv
from diffusion_policy.real_world.spacemouse_shared_memory import Spacemouse
from diffusion_policy.common.precise_sleep import precise_wait
from diffusion_policy.real_world.keystroke_counter import (
    KeystrokeCounter, Key, KeyCode
)


@click.command()
@click.option('--output', '-o', required=True, help="Directory to save demonstration dataset.")
@click.option('--robot_ip', '-ri', default='127.0.0.1', help="Robot ZMQ server IP address")
@click.option('--robot_port', '-rp', default=8765, type=int, help="Robot ZMQ server port")
@click.option('--vis_camera_idx', default=0, type=int, help="Which camera to visualize.")
@click.option('--frequency', '-f', default=20, type=float, help="Control frequency in Hz.")
@click.option('--command_latency', '-cl', default=0.01, type=float, 
              help="Latency between receiving SpaceMouse command to executing on Robot in Sec.")
@click.option('--pos_speed', default=0.3, type=float, help="Position speed multiplier (m/s at max input).")
@click.option('--ori_speed', default=0.6, type=float, help="Orientation speed multiplier (rad/s at max input).")
@click.option('--gripper_speed', default=0.10, type=float, help="Continuous gripper speed (open/close) in m/s.")
@click.option('--max_gripper_width', default=0.08, type=float, help="Maximum gripper width in meters.")
@click.option('--camera_paths', '-c', default=None, multiple=True,
              help="V4L camera device paths (e.g., /dev/video0). If not specified, auto-detect.")
def main(
    output: str,
    robot_ip: str,
    robot_port: int,
    vis_camera_idx: int,
    frequency: float,
    command_latency: float,
    pos_speed: float,
    ori_speed: float,
    gripper_speed: float,
    max_gripper_width: float,
    camera_paths: tuple,
):
    dt = 1 / frequency
    
    # Convert camera_paths tuple to list or None
    cam_paths = list(camera_paths) if camera_paths else None
    
    with SharedMemoryManager() as shm_manager:
        with KeystrokeCounter() as key_counter, \
             Spacemouse(shm_manager=shm_manager, deadzone=0.1, max_value=500) as sm, \
             Arx5RealEnv(
                 output_dir=output,
                 robot_ip=robot_ip,
                 robot_port=robot_port,
                 frequency=frequency,
                 obs_image_resolution=(640, 480),
                 camera_serial_numbers=cam_paths,
                 enable_multi_cam_vis=False,
                 shm_manager=shm_manager
             ) as env:
            
            cv2.setNumThreads(1)
            time.sleep(1.0)
            
            # Get initial robot state
            robot_state = env.get_robot_state()
            target_pose = robot_state['ActualTCPPose'].copy()
            target_gripper_pos = robot_state['gripper_position']
            
            # Reset robot to home position before starting control
            print("Resetting robot to home position...")
            env.reset_to_home()
            time.sleep(2.0)  # Wait for robot to reset
            
            print('Ready!')
            print('SpaceMouse controls:')
            print('  - Move to control robot position and orientation')
            print('  - Left button: Open gripper')
            print('  - Right button: Close gripper')
            print('  - Both buttons: Reset to home')
            print('Keyboard controls:')
            print('  - C: Start recording')
            print('  - S: Stop recording')
            print('  - Q: Quit')
            print('  - Backspace: Drop last episode')
            
            # Get robot state after reset
            robot_state = env.get_robot_state()
            target_pose = robot_state['ActualTCPPose'].copy()
            target_gripper_pos = robot_state['gripper_position']
            
            # Button state tracking
            prev_button_left = False
            prev_button_right = False
            
            t_start = time.monotonic()
            iter_idx = 0
            stop = False
            is_recording = False
            target_gripper_pos = 0.0
            # pre_gripper_open = 0
            
            while not stop:
                # Calculate timing
                t_cycle_end = t_start + (iter_idx + 1) * dt
                t_sample = t_cycle_end - command_latency
                t_command_target = t_cycle_end + dt
                
                # Get observation
                obs = env.get_obs()
                
                # Handle key presses
                press_events = key_counter.get_press_events()
                for key_stroke in press_events:
                    if key_stroke == KeyCode(char='q'):
                        # Exit program
                        stop = True
                    elif key_stroke == KeyCode(char='c'):
                        # Start recording
                        env.start_episode(t_start + (iter_idx + 2) * dt - time.monotonic() + time.time())
                        key_counter.clear()
                        is_recording = True
                        print('Recording started!')
                    elif key_stroke == KeyCode(char='s'):
                        # Stop recording
                        env.end_episode()
                        key_counter.clear()
                        is_recording = False
                        print('Recording stopped.')
                    elif key_stroke == Key.backspace:
                        # Delete the most recent recorded episode
                        if click.confirm('Are you sure to drop an episode?'):
                            env.drop_episode()
                            key_counter.clear()
                            is_recording = False
                
                stage = key_counter[Key.space]
                
                # Visualize
                vis_key = f'camera_{vis_camera_idx}'
                if vis_key in obs:
                    vis_img = obs[vis_key][-1].copy()
                    # Convert RGB to BGR for OpenCV
                    if vis_img.dtype == np.float32:
                        vis_img = (vis_img * 255).astype(np.uint8)
                    vis_img = vis_img[..., ::-1]
                    # Ensure array is contiguous for OpenCV
                    vis_img = np.ascontiguousarray(vis_img)
                else:
                    vis_img = np.zeros((480, 640, 3), dtype=np.uint8)
                
                episode_id = env.replay_buffer.n_episodes
                text = f'Episode: {episode_id}, Stage: {stage}'
                if is_recording:
                    text += ', Recording!'
                cv2.putText(
                    vis_img, 
                    text, 
                    (10, 30),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=1,
                    thickness=2,
                    color=(255, 255, 255)
                )
                
                # # Show robot state
                # robot_state = env.get_robot_state()
                # pos_text = f'Pos: {target_pose[:3].round(3)}'
                # cv2.putText(
                #     vis_img, pos_text, (10, 40),
                #     fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                #     fontScale=0.3,
                #     thickness=1,
                #     color=(255, 255, 255)
                # )
                # gripper_text = f'Gripper: {target_gripper_pos:.3f}'
                # cv2.putText(
                #     vis_img, gripper_text, (10, 55),
                #     fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                #     fontScale=0.3,
                #     thickness=1,
                #     color=(255, 255, 255)
                # )
                
                cv2.imshow('ARX5 Data Collection', vis_img)
                cv2.pollKey()
                
                precise_wait(t_sample)
                
                # Get SpaceMouse state
                sm_state = sm.get_motion_state_transformed()
                button_left = sm.is_button_pressed(0)
                button_right = sm.is_button_pressed(1)
                
                # Handle button presses
                if button_left and button_right:
                    # Both buttons: Reset to home
                    print("Resetting to home position...")
                    env.reset_to_home()
                    # time.sleep(2.0)  # Wait for robot to reset
                    robot_state = env.get_robot_state()
                    target_pose = robot_state['ActualTCPPose'].copy()
                    target_gripper_pos = 0.0
                    # gripper_open = 0
                    # pre_gripper_open = gripper_open
                    iter_idx += 1
                    continue
                
                # Continuous gripper control (like spacemouse_teleop.py)
                if button_left and not button_right:
                    # gripper_open = 1  # Open gripper
                    # pre_gripper_open = gripper_open
                    gripper_cmd = 1
                elif button_right and not button_left:
                    # gripper_open = 0  # Close gripper
                    # pre_gripper_open = gripper_open
                    gripper_cmd = -1
                else:
                    # gripper_open = pre_gripper_open  # Maintain previous command
                    gripper_cmd = 0
                
                # Update gripper position continuously
                target_gripper_pos += gripper_cmd * gripper_speed * dt
                
                # Clamp gripper position to valid range
                target_gripper_pos = max(0.0, min(max_gripper_width, target_gripper_pos))
                
                # Calculate position and orientation deltas
                dpos = sm_state[:3] * (pos_speed * dt)
                drot_xyz = sm_state[3:] * (ori_speed * dt)
                
                # Apply position change
                target_pose[:3] += dpos
                
                # Apply orientation change
                drot = st.Rotation.from_euler('xyz', drot_xyz)
                target_pose[3:] = (drot * st.Rotation.from_rotvec(target_pose[3:])).as_rotvec()
                
                # Build action
                action = np.zeros(7)
                action[:6] = target_pose
                # action[6] = gripper_open
                action[6] = target_gripper_pos
                
                # Execute action
                env.exec_actions(
                    actions=[action],
                    timestamps=[t_command_target - time.monotonic() + time.time()],
                    stages=[stage]
                )
                
                precise_wait(t_cycle_end)
                iter_idx += 1
            
            print("Exiting...")
            env.reset_to_home()
            


if __name__ == '__main__':
    main()
