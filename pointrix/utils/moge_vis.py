"""
MoGe 深度可视化工具

从 MoGe 项目提取的深度可视化函数，用于保持一致的可视化风格。
核心逻辑：
1. 将深度转换为视差 (disparity = 1/depth)
2. 使用视差的分位数进行归一化
3. 映射到 colormap，近处显示为暖色，远处显示为冷色
"""

from typing import *

import numpy as np
import matplotlib


def colorize_depth(depth: np.ndarray, mask: np.ndarray = None, normalize: bool = True, cmap: str = 'Spectral') -> np.ndarray:
    """
    将深度图转换为彩色可视化图像
    
    Args:
        depth: 深度图 (HxW)，单位为米
        mask: 可选的布尔掩码 (HxW)，True 表示有效像素
        normalize: 是否使用分位数归一化视差
        cmap: matplotlib colormap 名称
        
    Returns:
        彩色深度图 (HxWx3)，uint8，范围 [0, 255]
        
    处理逻辑：
        - 深度转视差：disp = 1 / depth
        - 分位数归一化：使用 0.1% 和 99% 分位数
        - 颜色映射：colormap(1.0 - disp)，让近处（大视差）显示为暖色
    """
    if mask is None:
        depth = np.where(depth > 0, depth, np.nan)
    else:
        depth = np.where((depth > 0) & mask, depth, np.nan)
    disp = 1 / depth
    if normalize:
        min_disp, max_disp = np.nanquantile(disp, 0.001), np.nanquantile(disp, 0.99)
        disp = (disp - min_disp) / (max_disp - min_disp)
    colored = np.nan_to_num(matplotlib.colormaps[cmap](1.0 - disp)[..., :3], 0)
    colored = np.ascontiguousarray((colored.clip(0, 1) * 255).astype(np.uint8))
    return colored


def colorize_depth_gt(depth: np.ndarray, mask: np.ndarray = None, cmap: str = 'Spectral') -> np.ndarray:
    """
    使用仿射变换（线性归一化）可视化深度图
    
    Args:
        depth: 深度图 (HxW)，单位为米
        mask: 可选的布尔掩码 (HxW)
        cmap: matplotlib colormap 名称
        
    Returns:
        彩色深度图 (HxWx3)，uint8，范围 [0, 255]
        
    注意：此函数直接对深度（而非视差）进行归一化，不遵循 MoGe 的视差逻辑
    """
    if mask is not None:
        depth = np.where(mask, depth, np.nan)

    min_depth, max_depth = np.nanquantile(depth, 0.001), np.nanquantile(depth, 0.999)
    depth = (depth - min_depth) / (max_depth - min_depth)
    colored = np.nan_to_num(matplotlib.colormaps[cmap](depth)[..., :3], 0)
    colored = np.ascontiguousarray((colored.clip(0, 1) * 255).astype(np.uint8))
    return colored
