"""
ARX5 Real Environment for Data Collection and Policy Deployment

This environment integrates:
- ARX5 robot arm control via ZMQ (using Arx5Controller)
- Multiple cameras (2x RealSense D435 + 1x USB wrist camera)
- Data recording with replay buffer and video recording

Based on umi-arx/modules/arx5_env.py architecture.
"""

from typing import Optional, List, Dict
import pathlib
import numpy as np
import time
import shutil
import math
from multiprocessing.managers import SharedMemoryManager

from diffusion_policy.real_world.arx5_controller import Arx5Controller
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.timestamp_accumulator import (
    TimestampActionAccumulator,
    ObsAccumulator,
)
from diffusion_policy.real_world.multi_uvc_camera import MultiUvcCamera
from diffusion_policy.real_world.video_recorder import VideoRecorder
from diffusion_policy.real_world.multi_camera_visualizer import MultiCameraVisualizer
from diffusion_policy.common.cv2_util import (
    get_image_transform, optimal_row_cols)
from diffusion_policy.common.usb_util import reset_all_elgato_devices, get_sorted_v4l_paths
from diffusion_policy.common.interpolation_util import get_interp1d, PoseInterpolator

class Arx5RealEnv:
    """
    Real environment for ARX5 robot arm with multi-camera observation.
    
    Uses the same architecture as umi-arx/modules/arx5_env.py:
    - Arx5Controller for robot control via ZMQ
    - MultiUvcCamera for camera handling
    - ReplayBuffer for data storage
    
    Supports:
    - 2x Intel RealSense D435 cameras (via capture cards or direct USB)
    - 1x USB wrist camera
    - ARX5 robot arm control
    - Data recording to zarr replay buffer with video
    """
    
    def __init__(
        self,
        # required params
        output_dir: str,
        robot_ip: str = "127.0.0.1",
        robot_port: int = 8765,
        # env params
        frequency: float = 20.0,
        # obs
        n_obs_steps: int = 2,
        obs_image_resolution: tuple = (640,480),
        max_obs_buffer_size: int = 60,
        obs_float32: bool = False,
        # camera params
        camera_serial_numbers: Optional[List[str]] = None,  # V4L device paths
        camera_reorder: Optional[List[int]] = None,
        # timing params
        camera_obs_latency: float = 0.005,
        robot_obs_latency: float = 0.005,
        # obs horizons (in steps)
        camera_obs_horizon: int = 2,
        robot_obs_horizon: int = 2,
        camera_down_sample_steps: int = 1,
        robot_down_sample_steps: int = 1,
        # video capture params
        video_capture_fps=30,
        video_capture_resolution=(640,480),
        # saving params
        record_raw_video=True,
        thread_per_video=2,
        video_crf=21,
        # action
        max_pos_speed: float = 0.25,
        max_rot_speed: float = 0.6,
        # vis params
        enable_multi_cam_vis: bool = True,
        multi_cam_vis_resolution: tuple = (640,480),
        # shared memory
        shm_manager: Optional[SharedMemoryManager] = None,
    ):
        output_dir = pathlib.Path(output_dir)
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        video_dir = output_dir.joinpath("videos")
        video_dir.mkdir(parents=True, exist_ok=True)
        zarr_path = str(output_dir.joinpath("replay_buffer.zarr").absolute())
        replay_buffer = ReplayBuffer.create_from_path(zarr_path=zarr_path, mode="a")

        if shm_manager is None:
            shm_manager = SharedMemoryManager()
            shm_manager.start()
        
        # Find and reset all Elgato capture cards.
        # Required to workaround a firmware bug.
        reset_all_elgato_devices()

        # Wait for all v4l cameras to be back online
        time.sleep(0.1)
        v4l_paths = get_sorted_v4l_paths()
        if camera_reorder is not None:
            paths = [v4l_paths[i] for i in camera_reorder]
            v4l_paths = paths
        
        # compute resolution for vis
        rw, rh, col, row = optimal_row_cols(
            n_cameras=len(v4l_paths),
            in_wh_ratio=video_capture_resolution[0]/video_capture_resolution[1],
            max_resolution=multi_cam_vis_resolution,
        )
        
        # For raw image recording, use identity transforms (no mask, no preprocessing)
        # Only resize to obs_image_resolution for observation
        color_tf = get_image_transform(
            input_res=video_capture_resolution,
            output_res=obs_image_resolution, 
            bgr_to_rgb=True)  # Convert BGR to RGB for observation
        color_transform = color_tf
        if obs_float32:
            color_transform = lambda x: color_tf(x).astype(np.float32) / 255
        
        vis_color_transform = get_image_transform(
            input_res=video_capture_resolution,
            output_res=(rw, rh),
            bgr_to_rgb=False  # Keep BGR for visualization
        )
        
        # Recording settings - record raw video without any transform
        recording_fps = video_capture_fps
        recording_pix_fmt = 'bgr24'
        
        # HACK: Separate video setting for each camera
        # All cameras are USB connected, use standard settings
        resolution = list()
        capture_fps = list()
        cap_buffer_size = list()
        video_recorder = list()
        transform = list()
        vis_transform = list()
        for i, path in enumerate(v4l_paths):
            # All USB cameras: use video_capture_resolution and video_capture_fps
            res = video_capture_resolution
            fps = video_capture_fps
            buf = 1
            
            resolution.append(res)
            capture_fps.append(fps)
            cap_buffer_size.append(buf)
            
            video_recorder.append(
                VideoRecorder.create_h264(
                    fps=video_capture_fps, 
                    codec='h264',
                    input_pix_fmt=recording_pix_fmt, 
                    crf=video_crf,
                    thread_type='FRAME',
                    thread_count=thread_per_video)
            )

            def tf(data, input_res=res):
                data['color'] = color_transform(data['color'])
                return data
            
            transform.append(tf)
            
            def vis_tf(data, input_res=res):
                data['color'] = vis_color_transform(data['color'])
                return data
            
            vis_transform.append(vis_tf)

        camera = MultiUvcCamera(
            dev_video_paths=v4l_paths,
            shm_manager=shm_manager,
            resolution=resolution,
            capture_fps=capture_fps,
            # send every frame immediately after arrival
            put_downsample=False,
            get_max_k=max_obs_buffer_size,
            receive_latency=camera_obs_latency,
            cap_buffer_size=cap_buffer_size,
            transform=transform,
            # vis_transform=vis_transform,
            video_recorder=video_recorder,
            verbose=False
        )

        # Multi camera visualization
        multi_cam_vis = None
        if enable_multi_cam_vis:
            multi_cam_vis = MultiCameraVisualizer(
              camera=camera,
              row=row,
              col=col,
              rgb_to_bgr=False
            )

        cube_diag = np.linalg.norm([1,1,1])
        
        # Initialize robot controller
        robot = Arx5Controller(
            shm_manager=shm_manager,
            robot_ip=robot_ip,
            robot_port=robot_port,
            max_pos_speed=max_pos_speed*cube_diag,
            max_rot_speed=max_rot_speed*cube_diag,
            frequency=200,
            verbose=True,
            receive_latency=robot_obs_latency,
        )

        # Store references
        self.camera = camera
        self.robot = robot
        self.multi_cam_vis = multi_cam_vis
        self.shm_manager = shm_manager
        
        # Params
        self.frequency = frequency
        self.n_obs_steps = n_obs_steps
        self.video_capture_fps = video_capture_fps
        self.max_obs_buffer_size = max_obs_buffer_size
        self.max_pos_speed = max_pos_speed
        self.max_rot_speed = max_rot_speed
        
        # Timing
        self.camera_obs_latency = camera_obs_latency
        self.camera_down_sample_steps = camera_down_sample_steps
        self.robot_down_sample_steps = robot_down_sample_steps
        self.camera_obs_horizon = camera_obs_horizon
        self.robot_obs_horizon = robot_obs_horizon
        
        # Recording
        self.output_dir = output_dir
        self.video_dir = video_dir
        self.replay_buffer = replay_buffer
        
        # Temp memory buffers
        self.last_camera_data = None
        
        # Recording buffers
        self.obs_accumulator = None
        self.action_accumulator = None
        self.stage_accumulator = None
        
        self.start_time = None
        self.last_time_step = 0

    # ======== start-stop API =============
    @property
    def is_ready(self):
        return self.camera.is_ready and self.robot.is_ready

    def start(self, wait=True):
        self.camera.start(wait=False)
        self.robot.start(wait=False)
        if self.multi_cam_vis is not None:
            self.multi_cam_vis.start(wait=False)
        if wait:
            self.start_wait()

    def stop(self, wait=True):
        self.end_episode()
        if self.multi_cam_vis is not None:
            self.multi_cam_vis.stop(wait=False)
        self.robot.stop(wait=False)
        self.camera.stop(wait=False)
        if wait:
            self.stop_wait()

    def start_wait(self):
        self.camera.start_wait()
        self.robot.start_wait()
        if self.multi_cam_vis is not None:
            self.multi_cam_vis.start_wait()

    def stop_wait(self):
        self.robot.stop_wait()
        self.camera.stop_wait()
        if self.multi_cam_vis is not None:
            self.multi_cam_vis.stop_wait()

    # ========= context manager ===========
    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    # ========= async env API ===========
    def get_obs(self) -> dict:
        """
        Get observation dict with camera images and robot state.
        
        Timestamp alignment policy:
        - Camera observations are aligned to the latest camera timestamp
        - Robot observations are interpolated to camera timestamps
        
        Returns observation dict with keys:
        - camera_{idx}: camera images
        - robot0_eef_pos: end-effector position (3,)
        - robot0_eef_rot_axis_angle: end-effector rotation in axis-angle (3,)
        - robot0_gripper_width: gripper width (1,)
        - timestamp: observation timestamps
        """
        assert self.is_ready
        
        # get data
        # 30 Hz, camera_receive_timestamp
        k = math.ceil(self.n_obs_steps * (self.video_capture_fps / self.frequency))
        self.last_camera_data = self.camera.get(
            k=k, 
            out=self.last_camera_data)

        # 200 Hz Get robot data
        last_robot_data = self.robot.get_all_state()
        # both have more than n_obs_steps data

        # align camera obs timestamps
        dt = 1 / self.frequency
        last_timestamp = np.max([x['timestamp'][-1] for x in self.last_camera_data.values()])
        obs_align_timestamps = last_timestamp - (np.arange(self.n_obs_steps)[::-1] * dt)
        
        camera_obs = dict()
        for camera_idx, value in self.last_camera_data.items():
            this_timestamps = value['timestamp']
            this_idxs = list()
            for t in obs_align_timestamps:
                is_before_idxs = np.nonzero(this_timestamps < t)[0]
                this_idx = 0
                if len(is_before_idxs) > 0:
                    this_idx = is_before_idxs[-1]
                this_idxs.append(this_idx)
            # remap key - use camera_{idx} format for compatibility
            camera_obs[f'camera_{camera_idx}'] = value['color'][this_idxs]

        # align robot obs
        robot_timestamps = last_robot_data['robot_receive_timestamp']
        this_timestamps = robot_timestamps
        this_idxs = list()
        for t in obs_align_timestamps:
            is_before_idxs = np.nonzero(this_timestamps < t)[0]
            this_idx = 0
            if len(is_before_idxs) > 0:
                this_idx = is_before_idxs[-1]
            this_idxs.append(this_idx)
        
        # Get robot obs using interpolation for smoother values (like arx5_env.py)
        robot_pose_interpolator = PoseInterpolator(
            t=last_robot_data["robot_timestamp"], 
            x=last_robot_data["ActualTCPPose"]
        )
        gripper_pos_interpolator = get_interp1d(
            t=last_robot_data["robot_timestamp"],
            x=last_robot_data["gripper_position"][..., None],
        )
        
        robot_pose = robot_pose_interpolator(obs_align_timestamps)
        gripper_pos = gripper_pos_interpolator(obs_align_timestamps)
        
        robot_obs = {
            'robot0_eef_pos': robot_pose[..., :3],
            'robot0_eef_rot_axis_angle': robot_pose[..., 3:],
            'robot0_gripper_width': gripper_pos,
        }

        # accumulate obs for recording
        if self.obs_accumulator is not None:
            self.obs_accumulator.put(
                data={
                    "robot0_eef_pose": last_robot_data["ActualTCPPose"],
                    "robot0_joint_pos": last_robot_data["ActualQ"],
                    "robot0_joint_vel": last_robot_data["ActualQd"],
                    "robot0_gripper_width": last_robot_data["gripper_position"][..., None],  # Add dimension here
                },
                timestamps=last_robot_data["robot_timestamp"],
            )
        
        # Build observation dict
        obs_data = dict(camera_obs)
        obs_data.update(robot_obs)
        obs_data['timestamp'] = obs_align_timestamps

        return obs_data

    def exec_actions(
        self,
        actions: np.ndarray,
        timestamps: np.ndarray,
        stages: Optional[np.ndarray]=None,
        compensate_latency: bool = False,
        dynamic_latency=False,
        robot_action_latency: float = 0.04,
    ):
        """
        Execute actions on the robot.
        
        Args:
            actions: Array of shape (N, 7) where each row is [x, y, z, rx, ry, rz, gripper]
            timestamps: Target timestamps for each action
            compensate_latency: Whether to compensate for action latency
            robot_action_latency: Latency compensation value
        """
        assert self.is_ready
        if not isinstance(actions, np.ndarray):
            actions = np.array(actions)
        if not isinstance(timestamps, np.ndarray):
            timestamps = np.array(timestamps)
        if stages is None:
            stages = np.zeros_like(timestamps, dtype=np.int64)
        elif not isinstance(stages, np.ndarray):
            stages = np.array(stages, dtype=np.int64)

        # Filter only future actions
        receive_time = time.time()
        is_new = timestamps > receive_time
        new_actions = actions[is_new]
        new_timestamps = timestamps[is_new]
        new_stages = stages[is_new]

        assert new_actions.shape[1] == 7, f"Expected action dim 7, got {new_actions.shape[1]}"

        # Schedule waypoints
        if not dynamic_latency:
            for i in range(len(new_actions)):
                r_latency = robot_action_latency if compensate_latency else 0.0
                r_actions = new_actions[i, :6]
                g_actions = new_actions[i, 6]
                self.robot.schedule_waypoint(
                    pose=r_actions,
                    gripper_pos=g_actions,  # Scale to gripper width in meters
                    target_time=new_timestamps[i] - r_latency,
                )
        else:
            for i in range(len(new_actions)):
                r_actions = new_actions[i, :6]
                g_actions = new_actions[i, 6]
                self.robot.add_waypoint(
                        pose=r_actions,
                        gripper_pos=g_actions,
                        target_time=new_timestamps[i],
                )
                self.robot.update_trajectory()

        # Record actions
        if self.action_accumulator is not None:
            self.action_accumulator.put(new_actions, new_timestamps)
        if self.stage_accumulator is not None:
            self.stage_accumulator.put(new_stages, new_timestamps)

    def get_robot_state(self):
        """Get current robot state."""
        return self.robot.get_state()

    def reset_to_home(self):
        """Reset robot to home position."""
        self.robot.reset_to_home()

    # ========= Recording API =============
    def start_episode(self, start_time=None):
        """Start recording an episode."""
        if start_time is None:
            start_time = time.time()
        self.start_time = start_time

        assert self.is_ready

        # Prepare recording
        episode_id = self.replay_buffer.n_episodes
        this_video_dir = self.video_dir.joinpath(str(episode_id))
        this_video_dir.mkdir(parents=True, exist_ok=True)
        
        n_cameras = self.camera.n_cameras
        video_paths = list()
        for i in range(n_cameras):
            video_paths.append(str(this_video_dir.joinpath(f"{i}.mp4").absolute()))

        # Start recording on realsense
        self.camera.restart_put(start_time=start_time)
        self.camera.start_recording(video_path=video_paths, start_time=start_time)

        # Create accumulators
        self.obs_accumulator = ObsAccumulator()
        self.action_accumulator = TimestampActionAccumulator(
            start_time=start_time, dt=1 / self.frequency
        )
        self.stage_accumulator = TimestampActionAccumulator(
            start_time=start_time,
            dt=1/self.frequency
        )
        print(f"Episode {episode_id} started!")

    def end_episode(self):
        """Stop recording and save episode."""
        assert self.is_ready

        # Stop video recorder
        self.camera.stop_recording()

        if self.obs_accumulator is not None:
            assert self.action_accumulator is not None
            assert self.stage_accumulator is not None

            # Get end time
            end_time = float("inf")
            for key, value in self.obs_accumulator.timestamps.items():
                end_time = min(end_time, value[-1])
            end_time = min(end_time, self.action_accumulator.timestamps[-1])

            actions = self.action_accumulator.actions
            action_timestamps = self.action_accumulator.timestamps
            n_steps = 0
            if np.sum(self.action_accumulator.timestamps <= end_time) > 0:
                n_steps = (
                    np.nonzero(self.action_accumulator.timestamps <= end_time)[0][-1]
                    + 1
                )

            if n_steps > 0:
                timestamps = action_timestamps[:n_steps]
                episode = {
                    "timestamp": timestamps,
                    "action": actions[:n_steps],
                }
                
                # Interpolate robot observations
                robot_pose_interpolator = PoseInterpolator(
                    t=np.array(self.obs_accumulator.timestamps["robot0_eef_pose"]),
                    x=np.array(self.obs_accumulator.data["robot0_eef_pose"]),
                )
                robot_pose = robot_pose_interpolator(timestamps)
                episode["robot0_eef_pos"] = robot_pose[:, :3]
                episode["robot0_eef_rot_axis_angle"] = robot_pose[:, 3:]
                
                joint_pos_interpolator = get_interp1d(
                    np.array(self.obs_accumulator.timestamps["robot0_joint_pos"]),
                    np.array(self.obs_accumulator.data["robot0_joint_pos"]),
                )
                joint_vel_interpolator = get_interp1d(
                    np.array(self.obs_accumulator.timestamps["robot0_joint_vel"]),
                    np.array(self.obs_accumulator.data["robot0_joint_vel"]),
                )
                episode["robot0_joint_pos"] = joint_pos_interpolator(timestamps)
                episode["robot0_joint_vel"] = joint_vel_interpolator(timestamps)

                gripper_interpolator = get_interp1d(
                    t=np.array(self.obs_accumulator.timestamps["robot0_gripper_width"]),
                    x=np.array(self.obs_accumulator.data["robot0_gripper_width"]),
                )
                episode["robot0_gripper_width"] = gripper_interpolator(timestamps)

                self.replay_buffer.add_episode(episode, compressors="disk")
                episode_id = self.replay_buffer.n_episodes - 1
                print(f"Episode {episode_id} saved!")

            self.obs_accumulator = None
            self.action_accumulator = None
            self.stage_accumulator = None

    def drop_episode(self):
        """Drop the current episode without saving."""
        self.end_episode()
        self.replay_buffer.drop_episode()
        episode_id = self.replay_buffer.n_episodes
        this_video_dir = self.video_dir.joinpath(str(episode_id))
        if this_video_dir.exists():
            shutil.rmtree(str(this_video_dir))
        print(f"Episode {episode_id} dropped!")
