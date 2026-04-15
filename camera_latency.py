import time
import numpy as np
from diffusion_policy.real_world.multi_uvc_camera import MultiUvcCamera

# 使用 /dev/video1 测试摄像头延迟
dev_video_paths = ["/dev/video19"]
camera = MultiUvcCamera(
    dev_video_paths=dev_video_paths,
    resolution=(640, 480),
    capture_fps=30,
    get_max_k=10,
    receive_latency=0.0,
)
camera.start()

latencies = []
for _ in range(100):  # 建议先测100帧
    receive_time = time.time()
    data = camera.get(k=1)
    capture_time = data[0]['timestamp'][-1]
    latency = receive_time - capture_time
    latencies.append(latency)

# 分析
latencies = np.array(latencies)
print(f"Mean latency: {np.mean(latencies):.4f}s")
print(f"95th percentile: {np.percentile(latencies, 95):.4f}s")