import os
import zarr
import numpy as np

def check_zarr_group(group, current_path=""):
    """递归检查 Zarr 组内的所有数据项，找出 NaN, Inf 和异常极值"""
    for key in group.keys():
        item = group[key]
        full_path = f"{current_path}/{key}" if current_path else key
        
        if isinstance(item, zarr.hierarchy.Group):
            # 如果是组（Group），继续往下递归
            check_zarr_group(item, full_path)
        elif isinstance(item, zarr.core.Array):
            # 如果是数组（Array），开始严谨检查数值
            print(f"正在检查通道: {full_path} ...")
            data_array = item[:]
            
            # 只有数值型数据（浮点数、整数）才需要检查异常值
            if np.issubdtype(data_array.dtype, np.number):
                nan_count = np.isnan(data_array).sum()
                inf_count = np.isinf(data_array).sum()
                
                # 检查归一化潜在的隐患：最大值和最小值完全相等（会导致除以 0）
                # 针对多维数组，我们整体看它的 min/max
                max_val = np.max(data_array)
                min_val = np.min(data_array)
                
                # 逐维度检查是否有“某一路信号全程静止”导致方差为 0 的情况
                # 比如实际动作是 7 维 [x,y,z,rx,ry,rz,gripper]，我们按最后一维（特征维）统计
                if data_array.ndim > 1:
                    # 假设最后一维是特征通道
                    axis_min = np.min(data_array, axis=tuple(range(data_array.ndim - 1)))
                    axis_max = np.max(data_array, axis=tuple(range(data_array.ndim - 1)))
                    zero_variance_channels = np.where(axis_max - axis_min == 0)[0]
                else:
                    zero_variance_channels = [] if (max_val - min_val) != 0 else [0]

                # 打印异常报告
                if nan_count > 0 or inf_count > 0 or len(zero_variance_channels) > 0:
                    print(f"\n❌ [发现致命问题] 在路径 [{full_path}] 中:")
                    if nan_count > 0:
                        print(f"   ⚠️ 包含 NaN 数量: {nan_count}")
                    if inf_count > 0:
                        print(f"   ⚠️ 包含 Inf 数量: {inf_count}")
                    if len(zero_variance_channels) > 0:
                        print(f"   ⚠️ 发现第 {zero_variance_channels} 维特征在整个数据集中完全没有变化！")
                        print(f"      这会导致 Stats Normalizer 在做 (x - min)/(max - min) 时除以 0 从而产生新的 NaN！")
                    print(f"   📊 当前通道数值范围: Min = {min_val}, Max = {max_val}\n")

if __name__ == "__main__":
    # 🎯 相对路径直接对应你命令行里的路径
    zarr_path = 'data/glue_random/replay_buffer.zarr'
    
    if not os.path.exists(zarr_path):
        print(f"❌ 错误：在当前目录下未找到数据集，请检查终端位置！当前绝对路径为: {os.getcwd()}")
        print(f"请确保该目录下存在: {zarr_path}")
    else:
        print(f"==================================================")
        print(f"开始严格扫描 Zarr 数据集: {zarr_path}")
        print(f"==================================================")
        try:
            dataset = zarr.open(zarr_path, mode='r')
            check_zarr_group(dataset)
            print("==================================================")
            print("扫描结束。若上方没有出现 ❌ 警告，说明原始 Zarr 数据数值健康。")
            print("==================================================")
        except Exception as e:
            print(f"文件读取失败，可能 Zarr 损坏或格式不兼容: {e}")