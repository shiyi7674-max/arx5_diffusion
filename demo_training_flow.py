"""
Diffusion Policy 训练流程示例代码
展示关键数据流动和维度变化
"""

import torch
import torch.nn as nn

# ============ 模拟配置 ============
batch_size = 4
n_obs_steps = 2
horizon = 16
n_action_steps = 8
action_dim = 7

print("="*60)
print("Diffusion Policy 训练流程演示")
print("="*60)

# ============ 1. 数据加载 ============
print("\n【步骤1：数据加载】")
print("-" * 60)

# 模拟一个batch的数据
batch = {
    'obs': {
        'camera_0': torch.randn(batch_size, n_obs_steps, 3, 240, 320),
        'camera_1': torch.randn(batch_size, n_obs_steps, 3, 240, 320),
        'camera_2': torch.randn(batch_size, n_obs_steps, 3, 240, 320),
        'robot0_eef_pos': torch.randn(batch_size, n_obs_steps, 3),
        'robot0_eef_rot_axis_angle': torch.randn(batch_size, n_obs_steps, 3),
        'robot0_gripper_width': torch.randn(batch_size, n_obs_steps, 1),
    },
    'action': torch.randn(batch_size, horizon, action_dim)
}

print(f"Batch大小: {batch_size}")
print(f"\n观察数据（Observation）:")
for key, val in batch['obs'].items():
    print(f"  {key:30s}: {list(val.shape)}")
print(f"\n动作标签（Ground Truth Action）:")
print(f"  action: {list(batch['action'].shape)}")
print(f"\n解释：")
print(f"  - 每个样本包含过去{n_obs_steps}帧的多模态观察")
print(f"  - 标签是未来{horizon}步的动作序列")

# ============ 2. 观察编码 ============
print("\n" + "="*60)
print("【步骤2：观察编码 - 提取条件特征】")
print("-" * 60)

# 2.1 展平时间维度
nobs = batch['obs']
batch_time_size = batch_size * n_obs_steps

print(f"\n2.1 展平时间维度 [B, T, ...] -> [B*T, ...]:")
this_nobs = {}
for key, val in nobs.items():
    # [B, T, ...] -> [B*T, ...]
    this_nobs[key] = val.reshape(-1, *val.shape[2:])
    print(f"  {key:30s}: {list(val.shape)} -> {list(this_nobs[key].shape)}")

# 2.2 模拟ResNet编码（简化版）
print(f"\n2.2 图像编码（ResNet18）:")
image_feature_dim = 512
image_features = []
for key in ['camera_0', 'camera_1', 'camera_2']:
    # 模拟ResNet输出
    feat = torch.randn(batch_time_size, image_feature_dim)
    image_features.append(feat)
    print(f"  {key} -> ResNet18 -> [{batch_time_size}, {image_feature_dim}]")

# 2.3 低维数据拼接
print(f"\n2.3 低维状态拼接:")
lowdim_data = torch.cat([
    this_nobs['robot0_eef_pos'],
    this_nobs['robot0_eef_rot_axis_angle'],
    this_nobs['robot0_gripper_width']
], dim=-1)
print(f"  robot_state: {list(lowdim_data.shape)}")

# 2.4 所有特征拼接
print(f"\n2.4 融合所有特征:")
all_features = torch.cat(image_features + [lowdim_data], dim=-1)
feature_dim = all_features.shape[-1]
print(f"  拼接特征: [{batch_time_size}, {feature_dim}]")
print(f"  = 3个相机*{image_feature_dim} + 低维{lowdim_data.shape[-1]} = {feature_dim}")

# 2.5 重塑为全局条件
print(f"\n2.5 重塑为全局条件向量:")
global_cond = all_features.reshape(batch_size, -1)
global_cond_dim = global_cond.shape[-1]
print(f"  global_cond: {list(global_cond.shape)}")
print(f"  = [B, T*feature_dim] = [B, {n_obs_steps}*{feature_dim}] = [B, {global_cond_dim}]")
print(f"\n  ✓ 这个向量包含了所有观察信息，将作为条件注入UNet！")

# ============ 3. 前向扩散 ============
print("\n" + "="*60)
print("【步骤3：前向扩散过程 - 添加噪声】")
print("-" * 60)

nactions = batch['action']
print(f"\n3.1 原始动作轨迹:")
print(f"  trajectory: {list(nactions.shape)}")

# 随机采样时间步
timesteps = torch.randint(0, 100, (batch_size,))
print(f"\n3.2 随机采样时间步:")
print(f"  timesteps: {timesteps.tolist()}")
print(f"  说明: 每个样本随机选择一个扩散时间步 t ∈ [0, 99]")

# 生成噪声
noise = torch.randn_like(nactions)
print(f"\n3.3 生成随机噪声:")
print(f"  noise: {list(noise.shape)}")

# 模拟添加噪声（简化的DDPM公式）
alpha_t = torch.rand(batch_size, 1, 1)  # 简化版
noisy_trajectory = torch.sqrt(alpha_t) * nactions + torch.sqrt(1 - alpha_t) * noise
print(f"\n3.4 添加噪声后的轨迹:")
print(f"  noisy_trajectory: {list(noisy_trajectory.shape)}")
print(f"  公式: noisy = √α_t * clean + √(1-α_t) * noise")
print(f"  - t越大，噪声越多")
print(f"  - t=0: 几乎是干净数据")
print(f"  - t=99: 几乎是纯噪声")

# ============ 4. UNet去噪网络 ============
print("\n" + "="*60)
print("【步骤4：UNet条件去噪网络】")
print("-" * 60)

# 4.1 时间步编码
time_embed_dim = 128
time_embedding = torch.randn(batch_size, time_embed_dim)
print(f"\n4.1 时间步编码:")
print(f"  timesteps: {list(timesteps.shape)} -> Sinusoidal Embedding ->")
print(f"  time_embedding: {list(time_embedding.shape)}")

# 4.2 拼接全局特征
print(f"\n4.2 拼接全局特征:")
global_feature = torch.cat([time_embedding, global_cond], dim=-1)
print(f"  time_embedding: {list(time_embedding.shape)}")
print(f"  + global_cond: {list(global_cond.shape)}")
print(f"  = global_feature: {list(global_feature.shape)}")

# 4.3 模拟UNet结构
print(f"\n4.3 UNet处理流程:")
print(f"  输入: noisy_trajectory {list(noisy_trajectory.shape)}")
print(f"  条件: global_feature {list(global_feature.shape)}")
print(f"\n  【下采样编码器】")
x = noisy_trajectory.transpose(1, 2)  # [B, 7, 16] for Conv1d
print(f"    输入: {list(x.shape)}")
h_list = []
for i, (in_ch, out_ch) in enumerate([(7, 256), (256, 512), (512, 1024)]):
    print(f"    Layer {i+1}:")
    # 模拟ConditionalResidualBlock（带FiLM调制）
    print(f"      - ResBlock + FiLM调制(global_feature)")
    x_temp = torch.randn(batch_size, out_ch, x.shape[-1])
    h_list.append(x_temp)
    print(f"      - 保存跳跃连接: {list(x_temp.shape)}")
    print(f"      - 下采样")
    x = torch.randn(batch_size, out_ch, x.shape[-1] // 2)
    print(f"      输出: {list(x.shape)}")

print(f"\n  【中间层】")
print(f"    - MidBlock + FiLM调制(global_feature)")
print(f"    - 输出: {list(x.shape)}")

print(f"\n  【上采样解码器 + 跳跃连接】")
for i in range(3):
    h = h_list.pop()
    print(f"    Layer {i+1}:")
    print(f"      - 拼接跳跃连接: {list(x.shape)} + {list(h.shape)}")
    x = torch.randn(batch_size, x.shape[1], x.shape[-1] * 2)
    print(f"      - ResBlock + FiLM调制(global_feature)")
    print(f"      - 上采样")
    print(f"      输出: {list(x.shape)}")

# 4.4 最终输出
pred = torch.randn(batch_size, horizon, action_dim)
print(f"\n4.4 最终输出:")
print(f"  predicted_noise: {list(pred.shape)}")

print(f"\n  🔑 关键: global_feature 在UNet的每一层都通过FiLM机制调制特征！")
print(f"     FiLM: out = conv(x) * scale(global_feature) + bias(global_feature)")

# ============ 5. 损失计算 ============
print("\n" + "="*60)
print("【步骤5：损失计算】")
print("-" * 60)

target = noise
pred_noise = pred
loss = ((pred_noise - target) ** 2).mean()

print(f"\n预测目标（Prediction Target）:")
print(f"  target (真实噪声): {list(target.shape)}")
print(f"  pred (预测噪声): {list(pred_noise.shape)}")
print(f"\n损失函数:")
print(f"  MSE Loss = mean((pred - target)²)")
print(f"  Loss值 (模拟): {loss.item():.4f}")

print(f"\n训练目标:")
print(f"  给定: (带噪声的动作, 时间步, 观察)")
print(f"  学习: 预测添加的噪声")
print(f"  最终: 模型学会如何根据观察条件去噪，生成合理的动作序列")

# ============ 6. 推理过程 ============
print("\n" + "="*60)
print("【步骤6：推理过程（采样）】")
print("-" * 60)

print(f"\n推理时的迭代去噪:")
print(f"  1. 编码当前观察 -> global_cond")
print(f"  2. 初始化: action = 纯噪声 {[batch_size, horizon, action_dim]}")
print(f"  3. 迭代去噪（例如8步）:")

num_inference_steps = 8
inference_timesteps = [99, 87, 75, 62, 50, 37, 25, 12]
for step, t in enumerate(inference_timesteps):
    print(f"     步骤 {step+1}: t={t}")
    print(f"       - 预测噪声: noise_pred = UNet(action, t, global_cond)")
    print(f"       - DDIM更新: action = ddim_step(action, noise_pred, t)")
    
print(f"  4. 最终动作: action[:, :{n_action_steps}, :]")
print(f"     (只执行前{n_action_steps}步，剩余用于平滑过渡)")

# ============ 总结 ============
print("\n" + "="*60)
print("【总结】")
print("="*60)

print(f"""
核心思想:
  将动作预测转化为条件生成问题
  
输入（条件）:
  ✓ 3个摄像头的RGB图像 (过去{n_obs_steps}帧)
  ✓ 机器人末端位置、姿态、夹爪状态 (过去{n_obs_steps}帧)
  
输出:
  ✓ 未来{horizon}步的动作轨迹 (实际执行前{n_action_steps}步)
  
训练:
  1. 随机时间步t采样
  2. 给干净动作添加噪声
  3. UNet预测噪声（条件是观察）
  4. MSE损失优化
  
推理:
  1. 从纯噪声开始
  2. 迭代{num_inference_steps}次去噪
  3. 每次用当前观察作为条件
  4. 得到最终动作序列
  
为什么有效:
  ✓ 多模态融合: ResNet处理图像 + 低维状态拼接
  ✓ 序列建模: 预测轨迹而非单步，保证平滑性
  ✓ 条件注入: FiLM机制在每层融入观察信息
  ✓ 迭代优化: 推理时多步去噪，比单次预测更robust
""")

print("\n" + "="*60)
print("流程演示完成！")
print("="*60)
