import os
import cv2
import zarr
import numpy as np
from pathlib import Path
from tqdm import tqdm

# =========================
# CONFIG
# =========================

REPLAY_BUFFER_PATH = "data/glue_random/replay_buffer.zarr"
VIDEOS_ROOT = "data/glue_random/videos"

FPS = 30.0

# output image size
TARGET_H = 240
TARGET_W = 320

CAMERA_NAMES = {
    0: "camera0_rgb",
    1: "camera1_rgb",
    2: "camera2_rgb"
}

# =========================
# LOAD ZARR
# =========================

root = zarr.open(REPLAY_BUFFER_PATH, mode='a')

data_group = root['data']
meta_group = root['meta']

timestamps = data_group['timestamp'][:]
episode_ends = meta_group['episode_ends'][:]

N = len(timestamps)

print("===========================")
print("Replay buffer info")
print("===========================")
print(f"Total timesteps: {N}")
print(f"Num episodes: {len(episode_ends)}")

# =========================
# CREATE RGB ARRAYS
# =========================

for cam_name in CAMERA_NAMES.values():
    if cam_name not in data_group:
        print(f"Creating {cam_name}...")

        data_group.create_dataset(
            cam_name,
            shape=(N, TARGET_H, TARGET_W, 3),
            chunks=(1, TARGET_H, TARGET_W, 3),
            dtype=np.uint8,
            overwrite=True
        )

# =========================
# BUILD EPISODE RANGES
# =========================

episode_ranges = []

start_idx = 0
for end_idx in episode_ends:
    episode_ranges.append((start_idx, end_idx))
    start_idx = end_idx

print("===========================")
print("Episode ranges")
print("===========================")
for i, (s, e) in enumerate(episode_ranges[:5]):
    print(f"Episode {i+1}: {s} -> {e}")

# =========================
# PROCESS EACH EPISODE
# =========================

for ep_idx, (start_idx, end_idx) in enumerate(episode_ranges):

    episode_id = ep_idx

    print("\n===========================")
    print(f"Processing Episode {episode_id}")
    print("===========================")

    episode_dir = Path(VIDEOS_ROOT) / str(episode_id)

    if not episode_dir.exists():
        print(f"Missing episode dir: {episode_dir}")
        continue

    episode_timestamps = timestamps[start_idx:end_idx]

    episode_start_time = episode_timestamps[0]

    video_caps = {}

    # open videos
    for cam_idx in CAMERA_NAMES.keys():

        video_path = episode_dir / f"{cam_idx}.mp4"

        if not video_path.exists():
            print(f"Missing video: {video_path}")
            continue

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print(f"Failed to open {video_path}")
            continue

        video_caps[cam_idx] = cap

    if len(video_caps) == 0:
        print("No videos loaded.")
        continue

    # cache frames
    frame_cache = {}

    for cam_idx, cap in video_caps.items():

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frames = []

        print(f"Loading camera {cam_idx} frames ({total_frames})")

        for _ in tqdm(range(total_frames)):
            ret, frame = cap.read()

            if not ret:
                break

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (TARGET_W, TARGET_H))

            frames.append(frame)

        frame_cache[cam_idx] = np.array(frames)

        cap.release()

    # write replay buffer
    for local_idx in tqdm(range(len(episode_timestamps))):

        global_idx = start_idx + local_idx

        relative_t = episode_timestamps[local_idx] - episode_start_time

        frame_idx = int(round(relative_t * FPS))

        for cam_idx, cam_name in CAMERA_NAMES.items():

            if cam_idx not in frame_cache:
                continue

            frames = frame_cache[cam_idx]

            frame_idx_clamped = min(frame_idx, len(frames)-1)

            data_group[cam_name][global_idx] = frames[frame_idx_clamped]

print("\n===========================")
print("RGB embedding complete")
print("===========================")