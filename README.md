# ARX5 Diffusion Policy

基于 diffusion_policy 框架的 ARX5 机械臂控制与学习系统。

## 系统架构

本系统参考 `umi-arx` 的架构设计，主要包含以下模块：

```
arx5_diffusion/
├── modules/                    # 核心模块
│   ├── arx5_controller.py      # ARX5机器人控制器（ZMQ通信）
│   ├── arx5_zmq_client.py      # ZMQ客户端
│   ├── pose_trajectory_interpolator.py  # 轨迹插值
│   ├── replay_buffer.py        # 数据存储（Zarr格式）
│   └── timestamp_accumulator.py # 时间戳累积器
├── shared_memory/              # 共享内存工具
│   ├── shared_memory_queue.py
│   ├── shared_memory_ring_buffer.py
│   └── shared_ndarray.py
├── utils/                      # 工具函数
│   ├── other_util.py          # precise_wait等
│   ├── cv2_util.py            # 图像处理工具
│   ├── interpolation_util.py  # 插值工具
│   └── usb_util.py            # USB设备工具
├── peripherals/                # 外设接口
│   ├── multi_uvc_camera.py    # 多相机接口
│   ├── uvc_camera.py          # 单相机接口
│   ├── video_recorder.py      # 视频录制
│   ├── multi_camera_visualizer.py  # 多相机可视化
│   └── keystroke_counter.py   # 键盘输入
├── config/                     # 配置文件
│   ├── task/
│   │   └── arx5_image.yaml    # ARX5任务配置
│   └── train_diffusion_unet_arx5_workspace.yaml
├── dataset/
│   └── arx5_image_dataset.py  # ARX5数据集类
├── arx5_real_env.py           # ARX5真实环境接口
├── spacemouse.py              # SpaceMouse接口
├── collect_data.py            # 数据采集脚本
├── policy_inference_server.py # 策略推理服务
└── eval_arx5.py               # 策略评估脚本
```

## 系统要求

### 硬件
- ARX5 机械臂（X5 或 L5 型号）
- 3Dconnexion SpaceMouse
- 相机：
  - 2x Intel RealSense D435（通过采集卡或直接USB）
  - 1x USB 腕部相机
- NVIDIA GPU（用于训练和推理）

### 软件
- Ubuntu 20.04/22.04
- Python 3.8+
- CUDA 11.x+
- spacenavd（SpaceMouse驱动）

## 安装

1. 安装系统依赖：
```bash
# SpaceMouse驱动
sudo apt install spacenavd
sudo systemctl enable spacenavd
sudo systemctl start spacenavd

# 视频编码支持
sudo apt install ffmpeg
```

2. 创建Python环境：
```bash
conda create -n arx5_dp python=3.10
conda activate arx5_dp

# 安装PyTorch
pip install torch torchvision

# 安装其他依赖
pip install hydra-core omegaconf zarr numcodecs
pip install opencv-python pyzmq click dill
pip install scipy numpy
pip install spnav pynput
pip install pyrealsense2  # 如果使用RealSense直接USB连接
```

3. 安装 diffusion_policy：
```bash
cd diffusion_policy
pip install -e .
```

## 使用方法

### 1. 启动机器人ZMQ服务器

首先需要在ARX5机器人端启动ZMQ服务器：
```bash
# 在机器人控制端运行
python arx5_zmq_server.py --port 8765
```

### 2. 数据采集

使用SpaceMouse控制机器人并采集数据：
```bash
python arx5_diffusion/collect_data.py \
    --output data/arx5_demo \
    --robot_ip 127.0.0.1 \
    --robot_port 8765 \
    --frequency 20 \
    --pos_speed 0.3 \
    --ori_speed 0.8
```

**控制方式：**
- SpaceMouse移动：控制机器人位置和姿态
- 左键：打开夹爪
- 右键：关闭夹爪
- 同时按两键：复位到初始位置
- 键盘 'C'：开始录制
- 键盘 'S'：停止录制
- 键盘 'Q'：退出程序
- 键盘 Backspace：删除上一个episode

### 3. 训练

使用采集的数据训练diffusion policy：
```bash
cd diffusion_policy

python train.py --config-name=train_diffusion_unet_arx5_workspace \
    task.dataset_path=../data/arx5_demo/replay_buffer.zarr \
    training.device=cuda:0 \
    training.seed=42
```

### 4. 部署与评估

#### 4.1 启动策略推理服务器
```bash
python arx5_diffusion/policy_inference_server.py \
    --checkpoint outputs/train_arx5/checkpoints/latest.ckpt \
    --port 8766 \
    --device cuda:0
```

#### 4.2 运行评估脚本
```bash
python arx5_diffusion/eval_arx5.py \
    --output data/eval_results \
    --robot_ip 127.0.0.1 \
    --robot_port 8765 \
    --policy_ip localhost \
    --policy_port 8766 \
    --frequency 20
```

**评估控制方式：**
- 人工模式：SpaceMouse控制，按'C'切换到策略控制
- 策略模式：自动执行，按'S'停止并返回人工模式
- 'Q'：退出程序

## 配置

### 任务配置 (config/task/arx5_image.yaml)

```yaml
name: arx5_image
image_shape: [3, 224, 224]

shape_meta:
  obs:
    camera0_rgb:
      shape: ${task.image_shape}
      type: rgb
    camera1_rgb:
      shape: ${task.image_shape}
      type: rgb
    camera2_rgb:
      shape: ${task.image_shape}
      type: rgb
    robot0_eef_pos:
      shape: [3]
      type: low_dim
    robot0_eef_rot_axis_angle:
      shape: [3]
      type: low_dim
    robot0_gripper_width:
      shape: [1]
      type: low_dim
  action:
    shape: [7]  # x, y, z, rx, ry, rz, gripper
```

### 训练配置

可在训练配置文件中调整：
- `horizon`: 预测时间步长
- `n_obs_steps`: 观测历史步数
- `n_action_steps`: 动作预测步数
- `obs_as_global_cond`: 是否使用全局条件

## 常见问题

### SpaceMouse无法连接
1. 检查spacenavd服务：`sudo systemctl status spacenavd`
2. 检查设备权限：`ls -la /dev/input/spnav*`

### 相机无法打开
1. 检查设备路径：`ls -la /dev/video*`
2. 检查权限：`sudo usermod -a -G video $USER`
3. 重启后生效

### ZMQ连接失败
1. 确认机器人服务器正在运行
2. 检查防火墙设置
3. 确认IP地址和端口正确

## 许可证

MIT License
