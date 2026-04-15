# Diffusion Policy 训练流程详解

## 一、数据流向

### 1.1 Batch 数据结构
```python
batch = {
    'obs': {
        'camera_0': [B, 2, 3, 240, 320],    # B个样本，2帧观察
        'camera_1': [B, 2, 3, 240, 320],
        'camera_2': [B, 2, 3, 240, 320],
        'robot0_eef_pos': [B, 2, 3],
        'robot0_eef_rot_axis_angle': [B, 2, 3],
        'robot0_gripper_width': [B, 2, 1]
    },
    'action': [B, 16, 7]  # 未来16步动作（ground truth）
}
```

### 1.2 归一化
```python
# diffusion_unet_hybrid_image_policy.py compute_loss()
nobs = self.normalizer.normalize(batch['obs'])      # 归一化观察
nactions = self.normalizer['action'].normalize(batch['action'])  # 归一化动作
```

---

## 二、条件编码（Condition Encoding）

### 2.1 观察编码器处理多模态输入

```python
# 将时间维度展平：[B, 2, ...] -> [B*2, ...]
this_nobs = dict_apply(nobs, 
    lambda x: x[:,:self.n_obs_steps,...].reshape(-1,*x.shape[2:]))

# 输入观察编码器（ResNet18）
nobs_features = self.obs_encoder(this_nobs)
# 输出：[B*2, feature_dim]

# 对于多个摄像头，特征会自动拼接
# camera_0: [B*2, 512] (ResNet18输出)
# camera_1: [B*2, 512]
# camera_2: [B*2, 512]
# lowdim:   [B*2, 7]   (3+3+1的拼接)
# 总特征: [B*2, 512+512+512+7] = [B*2, 1543]
```

### 2.2 全局条件（Global Conditioning）

```python
# 如果 obs_as_global_cond=True（ARX5配置使用此模式）
global_cond = nobs_features.reshape(batch_size, -1)
# [B*2, 1543] -> [B, 1543*2] = [B, 3086]
```

**关键点**：观察信息被编码为全局条件向量，在UNet的每一层都会被使用！

---

## 三、前向扩散过程（Forward Diffusion）

### 3.1 添加噪声

```python
# trajectory 就是要学习去噪的动作序列
trajectory = nactions  # [B, 16, 7]

# 随机采样时间步 t ∈ [0, 99]
timesteps = torch.randint(0, 100, (B,))

# 生成随机噪声
noise = torch.randn(trajectory.shape)  # [B, 16, 7]

# 根据时间步添加噪声（DDPM前向过程）
noisy_trajectory = sqrt(α_t) * trajectory + sqrt(1-α_t) * noise
```

**数学原理**：
- t=0: 完全是干净数据
- t=99: 几乎是纯噪声
- 训练目标：学会在任意 t 去噪

---

## 四、UNet去噪网络

### 4.1 输入到UNet

```python
pred = self.model(
    noisy_trajectory,    # [B, 16, 7] 带噪声的动作
    timesteps,           # [B] 时间步
    global_cond=global_cond  # [B, 3086] 观察条件
)
# 输出：[B, 16, 7] 预测的噪声（或干净数据）
```

### 4.2 UNet内部结构

```python
# conditional_unet1d.py forward()

# 1. 时间步编码
global_feature = self.diffusion_step_encoder(timesteps)  # [B, 128]

# 2. 拼接观察条件
global_feature = torch.cat([global_feature, global_cond], dim=-1)
# [B, 128 + 3086] = [B, 3214]

# 3. 下采样（Encoder）
x = sample  # [B, 16, 7]
for resnet, resnet2, downsample in self.down_modules:
    x = resnet(x, global_feature)      # 每一层都用global_feature
    x = resnet2(x, global_feature)
    h.append(x)
    x = downsample(x)

# 4. 中间层
for mid_module in self.mid_modules:
    x = mid_module(x, global_feature)

# 5. 上采样（Decoder）+ 跳跃连接
for resnet, resnet2, upsample in self.up_modules:
    x = torch.cat((x, h.pop()), dim=1)  # 跳跃连接
    x = resnet(x, global_feature)
    x = resnet2(x, global_feature)
    x = upsample(x)

# 6. 最终卷积
output = self.final_conv(x)  # [B, 16, 7]
```

**关键**：`global_feature` 通过 FiLM（Feature-wise Linear Modulation）机制注入到每一层！

```python
# conv1d_components.py ConditionalResidualBlock1D
class ConditionalResidualBlock1D(nn.Module):
    def forward(self, x, cond):
        # FiLM: 用条件调制特征
        scale, bias = self.cond_encoder(cond).chunk(2, dim=-1)
        out = self.conv1(x) * scale + bias
        out = self.conv2(out) * scale + bias
        return out + x
```

---

## 五、损失计算

```python
# 预测目标：噪声（epsilon prediction）
target = noise  # [B, 16, 7]
pred = model_output  # [B, 16, 7]

# MSE损失
loss = F.mse_loss(pred, target)
```

**训练目标**：给定 (noisy_action, timestep, observation)，学习预测添加的噪声

---

## 六、推理过程（采样）

训练完成后，推理时执行反向去噪：

```python
# diffusion_unet_hybrid_image_policy.py predict_action()

# 1. 编码当前观察
nobs_features = self.obs_encoder(obs)
global_cond = nobs_features.reshape(B, -1)

# 2. 从纯噪声开始
noisy_action = torch.randn([B, 16, 7])

# 3. 迭代去噪（例如8步DDIM）
for t in reversed([0, 12, 25, 37, 50, 62, 75, 87, 99]):
    # 预测噪声
    noise_pred = self.model(noisy_action, t, global_cond=global_cond)
    
    # DDIM更新规则
    noisy_action = ddim_step(noisy_action, noise_pred, t)

# 4. 得到最终动作
action = noisy_action[:, :8, :]  # 只取前8步执行
```

---

## 七、总结

### Diffusion Policy学什么？

1. **条件信息**：多模态观察（3个摄像头图像 + 机器人状态）
2. **学习目标**：在给定观察条件下，如何从噪声逐步去噪生成合理的动作序列
3. **输出**：未来16步动作序列（执行前8步）

### 为什么有效？

1. **多模态融合**：ResNet编码图像，拼接低维状态
2. **序列建模**：预测整个动作轨迹而非单步，保证动作平滑
3. **条件生成**：通过FiLM机制，观察信息深度融入去噪网络每一层
4. **迭代优化**：推理时多步去噪，比单次前向传播更robust

### 关键配置（ARX5）

```yaml
horizon: 16              # 预测16步
n_obs_steps: 2          # 用过去2步观察
n_action_steps: 8       # 执行前8步
num_inference_steps: 8  # 推理时去噪8步
obs_as_global_cond: True # 观察作为全局条件
```

### 数据形状流动图

```
Input Observation                    Global Condition
─────────────────                    ────────────────
camera_0: [B,2,3,240,320]   ─┐
camera_1: [B,2,3,240,320]   ─┼─> ResNet ─> [B*2,512]  ─┐
camera_2: [B,2,3,240,320]   ─┘                          │
robot_state: [B,2,7]        ────────────> [B*2,7]      ─┤
                                                         │
                                          Concat & Reshape
                                                         │
                                                         v
                                              [B, 3086] ─────┐
                                                             │
Noisy Action                                                 │
────────────                                                 │
[B, 16, 7]  ──────────────────────────────────────┐         │
                                                   │         │
Timestep                                           │         │
────────                                           v         v
[B] ──────> Time Encoder ──> [B, 128] ──> Concat ─┴─> [B, 3214]
                                                          │
                                                          │
                                               Global Feature
                                                          │
                                                          v
                                                    ┌─────────┐
                                                    │  UNet   │
                                                    │  每层都 │
                                                    │  使用   │
                                                    └─────────┘
                                                          │
                                                          v
                                              Predicted Noise/Action
                                                     [B, 16, 7]
```
