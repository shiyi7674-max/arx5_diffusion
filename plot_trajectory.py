#!/usr/bin/env python3
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np


def load_trajectory(path):
    with open(path, 'r') as f:
        return json.load(f)


def extract_data(traj_data):
    feedback_poses = []
    feedback_timestamps = []
    raw_actions_list = []
    action_pred_list = []
    action_timestamps = []

    for rec in traj_data.get('actions', []):
        action_timestamps.append(rec.get('timestamp'))
        if rec.get('raw_actions') is not None:
            raw_actions_list.append(np.asarray(rec['raw_actions'], dtype=np.float64))
        elif rec.get('commands') is not None:
            raw_actions_list.append(np.asarray(rec['commands'], dtype=np.float64))
        
        # Extract action_pred if available
        if rec.get('action_pred') is not None:
            action_pred_list.append(np.asarray(rec['action_pred'], dtype=np.float64))
        else:
            action_pred_list.append(None)

    if traj_data.get('feedback'):
        for fb in traj_data['feedback']:
            feedback_timestamps.append(fb['timestamp'])
            feedback_poses.append(fb['pose'])

    feedback_poses = np.asarray(feedback_poses, dtype=np.float64) if feedback_poses else np.zeros((0, 6), dtype=np.float64)
    feedback_timestamps = np.asarray(feedback_timestamps, dtype=np.float64) if feedback_timestamps else np.zeros(0, dtype=np.float64)
    action_timestamps = np.asarray(action_timestamps, dtype=np.float64) if action_timestamps else np.zeros(0, dtype=np.float64)

    return {
        'feedback_poses': feedback_poses,
        'feedback_timestamps': feedback_timestamps,
        'raw_actions_list': raw_actions_list,
        'action_pred_list': action_pred_list,
        'action_timestamps': action_timestamps,
    }


def compute_con(raw_actions_list, action_pred_list=None, steps_per_inference=6):
    """
    Compute CON (Consistency metric) using action predictions.
    
    Compare action_pred[i, He:He+Hf] with raw_actions[i+1, :Hf]
    where He = steps_per_inference (execution horizon)
          Hf = 4 (future condition horizon)
    
    Uses L1 norm (Manhattan distance) for comparison.
    """
    if action_pred_list is None or len(action_pred_list) < 1:
        return np.array([], dtype=np.float64), np.nan
    
    if len(raw_actions_list) < 2:
        return np.array([], dtype=np.float64), np.nan

    con_values = []
    He = steps_per_inference  # Execution horizon
    Hf = 4  # Future condition horizon
    
    for i in range(len(raw_actions_list) - 1):
        # Get action_pred from inference i
        action_pred = action_pred_list[i]
        if action_pred is None:
            continue
        if action_pred.ndim != 2:
            continue
        
        # Get actual actions from inference i+1
        curr_actions = raw_actions_list[i + 1]
        if curr_actions.ndim != 2:
            continue
        
        # Check if we have enough data
        if action_pred.shape[0] < He + Hf:
            continue
        if curr_actions.shape[0] < Hf:
            continue
        
        # Extract the overlapping parts
        # action_pred[i, He:He+Hf] - predicted future actions
        # curr_actions[i+1, :Hf] - actual executed actions
        pred_future = action_pred[He:He+Hf, :]  # [Hf, action_dim]
        actual_future = curr_actions[:Hf, :]     # [Hf, action_dim]
        
        # Compute L1 norm (mean absolute error)
        l1_norm = np.mean(np.abs(pred_future - actual_future))
        con_values.append(l1_norm)

    con_values = np.asarray(con_values, dtype=np.float64)
    return con_values, (float(np.mean(con_values)) if con_values.size > 0 else np.nan)


def compute_speed(positions, timestamps):
    if len(positions) < 2 or len(timestamps) < 2:
        return np.zeros(0, dtype=np.float64), np.nan

    dt = np.diff(timestamps)
    dt = np.maximum(dt, 1e-6)
    v = np.diff(positions, axis=0) / dt[:, None]
    speed = np.linalg.norm(v, axis=1)
    dt_med = float(np.median(dt)) if dt.size > 0 else np.nan
    return speed, dt_med


def compute_ldlj(speed_profile, dt):
    if len(speed_profile) < 4 or not np.isfinite(dt) or dt <= 0:
        return np.nan

    speed_profile = np.nan_to_num(speed_profile, nan=0.0, posinf=0.0, neginf=0.0)
    T = len(speed_profile) * dt
    v_peak = np.max(np.abs(speed_profile))
    if v_peak < 1e-10:
        return np.nan

    dv_dt = np.diff(speed_profile) / dt
    d2v_dt2 = np.diff(dv_dt) / dt
    integral = np.sum(d2v_dt2 ** 2) * dt
    dimensionless_jerk = (T ** 5 / (v_peak ** 2)) * integral

    if dimensionless_jerk < 1e-10:
        return np.nan
    return float(-np.log(dimensionless_jerk))


def compute_energy(positions, timestamps):
    """
    Compute energy as jerk integral (squared jerk integrated over time).
    
    Jerk is the third derivative of position (derivative of acceleration).
    Energy = integral of jerk^2 dt
    
    Args:
        positions: [N, 3] position trajectory
        timestamps: [N] timestamps
    
    Returns:
        energy: float, integrated squared jerk
    """
    if len(positions) < 4 or len(timestamps) < 4:
        return np.nan
    
    # Compute time differences
    dt = np.diff(timestamps)
    dt = np.maximum(dt, 1e-6)  # Avoid division by zero
    
    # First derivative: velocity
    velocity = np.diff(positions, axis=0) / dt[:, None]  # [N-1, 3]
    
    # Second derivative: acceleration
    dt_acc = (timestamps[1:-1] - timestamps[:-2] + timestamps[2:] - timestamps[1:-1]) / 2
    dt_acc = np.maximum(dt_acc, 1e-6)
    acceleration = np.diff(velocity, axis=0) / dt_acc[:, None]  # [N-2, 3]
    
    # Third derivative: jerk
    dt_jerk = (timestamps[2:-1] - timestamps[1:-2] + timestamps[3:] - timestamps[2:-1]) / 2
    dt_jerk = np.maximum(dt_jerk, 1e-6)
    jerk = np.diff(acceleration, axis=0) / dt_jerk[:, None]  # [N-3, 3]
    
    # Compute squared jerk magnitude
    jerk_magnitude_squared = np.sum(jerk ** 2, axis=1)  # [N-3]
    
    # Integrate using trapezoidal rule
    # Use dt_jerk as the time intervals for integration
    if len(jerk_magnitude_squared) < 2:
        return np.nan
    
    energy = np.trapz(jerk_magnitude_squared, timestamps[2:-1])
    
    return float(energy) if np.isfinite(energy) else np.nan


def compute_isj(positions, timestamps, target_freq=20.0):
    """
    Compute ISJ (Integral of Squared Jerk) using third-order finite difference.
    
    Jerk using third-order difference:
        j[k] = (p[k+2] - 3*p[k+1] + 3*p[k] - p[k-1]) / t^3
    
    ISJ:
        J_ISJ = sum(||j[k]||^2 * t)
    
    Dimension: m^2/s^5
    
    Args:
        positions: [N, 3] position trajectory
        timestamps: [N] timestamps
        target_freq: float, target frequency in Hz for downsampling (default: 20.0)
    
    Returns:
        isj: float, integral of squared jerk
        info: dict with diagnostic information
    """
    if len(positions) < 4 or len(timestamps) < 4:
        return np.nan, {}
    
    # Downsample to target frequency
    current_freq = 1.0 / np.median(np.diff(timestamps))
    if current_freq > target_freq * 1.5:  # Only downsample if significantly higher
        downsample_factor = int(np.round(current_freq / target_freq))
        positions_ds = positions[::downsample_factor]
        timestamps_ds = timestamps[::downsample_factor]
        print(f'  [ISJ] Downsampling from {current_freq:.1f}Hz to ~{1.0/np.median(np.diff(timestamps_ds)):.1f}Hz (factor={downsample_factor})')
    else:
        positions_ds = positions
        timestamps_ds = timestamps
    
    if len(positions_ds) < 4:
        return np.nan, {}
    
    # Compute median sampling interval
    dt = np.median(np.diff(timestamps_ds))
    if dt <= 0:
        return np.nan, {}
    
    # Compute jerk using third-order finite difference
    # j[k] = (p[k+2] - 3*p[k+1] + 3*p[k] - p[k-1]) / t^3
    # Valid for k = 1, 2, ..., N-3
    p = positions_ds  # [N, 3]
    jerk = (p[3:] - 3*p[2:-1] + 3*p[1:-2] - p[:-3]) / (dt**3)  # [N-3, 3]
    
    # Compute squared jerk magnitude: ||j[k]||^2
    jerk_squared_norm = np.sum(jerk**2, axis=1)  # [N-3]
    
    # Compute ISJ: sum(||j[k]||^2 * t)
    isj = np.sum(jerk_squared_norm) * dt
    
    # Diagnostic information
    info = {
        'dt': dt,
        'num_samples': len(positions_ds),
        'num_samples_original': len(positions),
        'jerk_mean': float(np.mean(np.sqrt(jerk_squared_norm))),
        'jerk_max': float(np.max(np.sqrt(jerk_squared_norm))),
        'position_range': float(np.max(np.linalg.norm(positions_ds, axis=1)) - np.min(np.linalg.norm(positions_ds, axis=1)))
    }
    
    return (float(isj) if np.isfinite(isj) else np.nan), info


def compute_task_duration(feedback_timestamps, action_timestamps):
    if len(feedback_timestamps) > 1:
        return float(feedback_timestamps[-1] - feedback_timestamps[0])
    if len(action_timestamps) > 1:
        return float(action_timestamps[-1] - action_timestamps[0])
    return np.nan


def plot_ee_trajectory(feedback_poses, feedback_timestamps, output_path):
    if len(feedback_poses) == 0:
        raise ValueError('No feedback trajectory found in file.')

    t0 = feedback_timestamps[0] if len(feedback_timestamps) > 0 else 0.0
    t_rel = feedback_timestamps - t0 if len(feedback_timestamps) == len(feedback_poses) else np.arange(len(feedback_poses))

    pos = feedback_poses[:, :3]

    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(2, 2)

    ax_xyz = fig.add_subplot(gs[0, :])
    ax_xyz.plot(t_rel, pos[:, 0], label='X')
    ax_xyz.plot(t_rel, pos[:, 1], label='Y')
    ax_xyz.plot(t_rel, pos[:, 2], label='Z')
    ax_xyz.set_xlabel('Time (s)')
    ax_xyz.set_ylabel('Position (m)')
    ax_xyz.set_title('End-Effector Position vs Time')
    ax_xyz.grid(True, alpha=0.3)
    ax_xyz.legend()

    ax_xy = fig.add_subplot(gs[1, 0])
    ax_xy.plot(pos[:, 0], pos[:, 1], linewidth=1.5)
    ax_xy.scatter(pos[0, 0], pos[0, 1], c='g', label='Start')
    ax_xy.scatter(pos[-1, 0], pos[-1, 1], c='r', label='End')
    ax_xy.set_xlabel('X (m)')
    ax_xy.set_ylabel('Y (m)')
    ax_xy.set_title('XY Projection')
    ax_xy.grid(True, alpha=0.3)
    ax_xy.legend()

    ax_3d = fig.add_subplot(gs[1, 1], projection='3d')
    ax_3d.plot(pos[:, 0], pos[:, 1], pos[:, 2], linewidth=1.5)
    ax_3d.scatter(pos[0, 0], pos[0, 1], pos[0, 2], c='g', s=40)
    ax_3d.scatter(pos[-1, 0], pos[-1, 1], pos[-1, 2], c='r', s=40)
    ax_3d.set_xlabel('X (m)')
    ax_3d.set_ylabel('Y (m)')
    ax_3d.set_zlabel('Z (m)')
    ax_3d.set_title('3D End-Effector Trajectory')

    plt.tight_layout()
    plt.show()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Plot one trajectory and compute CON/LDLJ/time metrics.')
    parser.add_argument('trajectory', type=str, help='Trajectory json file path')
    parser.add_argument('-o', '--output', type=str, default=None, help='Output plot image path')
    parser.add_argument('--steps_per_inference', type=int, default=6, help='steps_per_inference for CON')
    args = parser.parse_args()

    traj = load_trajectory(args.trajectory)
    data = extract_data(traj)

    output_path = args.output
    if output_path is None:
        stem, _ = os.path.splitext(args.trajectory)
        output_path = f'{stem}_ee_trajectory.png'

    plot_ee_trajectory(data['feedback_poses'], data['feedback_timestamps'], output_path)

    con_values, con_mean = compute_con(
        data['raw_actions_list'],
        action_pred_list=data.get('action_pred_list'),
        steps_per_inference=max(1, int(args.steps_per_inference)),
    )

    speed, dt = compute_speed(data['feedback_poses'][:, :3], data['feedback_timestamps'])
    ldlj = compute_ldlj(speed, dt)
    energy = compute_energy(data['feedback_poses'][:, :3], data['feedback_timestamps'])
    isj, isj_info = compute_isj(data['feedback_poses'][:, :3], data['feedback_timestamps'])
    duration = compute_task_duration(data['feedback_timestamps'], data['action_timestamps'])

    print(f'Plot saved: {output_path}')
    print('---- Metrics ----')
    print(f"Method: {traj.get('method', 'unknown')}")
    print(f"Episode: {traj.get('episode_id', 'unknown')}")
    print(f'CON mean: {con_mean if np.isfinite(con_mean) else float("nan"):.6f}')
    print(f'CON count: {len(con_values)}')
    print(f'LDLJ: {ldlj if np.isfinite(ldlj) else float("nan"):.6f}')
    print(f'Energy (jerk integral): {energy if np.isfinite(energy) else float("nan"):.6f}')
    print(f'ISJ (m^2/s^5): {isj if np.isfinite(isj) else float("nan"):.6e}')
    if isj_info:
        print(f'  - Sampling dt: {isj_info.get("dt", 0):.6f} s ({1/isj_info.get("dt", 1):.1f} Hz)')
        print(f'  - Num samples: {isj_info.get("num_samples", 0)} (original: {isj_info.get("num_samples_original", 0)})')
        print(f'  - Mean jerk magnitude: {isj_info.get("jerk_mean", 0):.2f} m/s^3')
        print(f'  - Max jerk magnitude: {isj_info.get("jerk_max", 0):.2f} m/s^3')
    print(f'Task time (s): {duration if np.isfinite(duration) else float("nan"):.6f}')


if __name__ == '__main__':
    main()
