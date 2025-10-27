import os
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Any, Dict, List

from pointrix.dataset.colmap_data import ColmapDataset
from pointrix.dataset.base_data import DATA_SET_REGISTRY, BaseDataset
from pointrix.logger.writer import Logger, ProgressLogger


@DATA_SET_REGISTRY.register()
class ColmapDepthNormalDataset(ColmapDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 🔧 保存原始帧索引映射（dataset索引 -> 原始帧编号）
        # 这样可以在获取下一帧时使用原始帧编号
        if self.split == "train":
            self.original_frame_indices = self.train_index
        else:
            self.original_frame_indices = self.val_index
    
    def load_observed_data(self, split):
        """Override to support .exr files for depth data and forward flow"""
        observed_data = []
        
        # Handle flow separately since it has different naming convention
        flow_dir = self.observed_data_dirs_dict.get('flow', None)
        flow_data = []
        if flow_dir is not None:
            flow_path = self.data_root / Path(flow_dir)
            if os.path.exists(flow_path):
                # Load forward flow: img{i}_to_img{i+1}.npy
                Logger.print(f"Loading flow data from {flow_path}")
                cached_progress = ProgressLogger(description='Loading flow data', suffix='iters/s')
                indices = self.train_index if split == "train" else self.val_index
                cached_progress.add_task(f'cache_flow', f'Loading {split} flow', len(indices))
                with cached_progress.progress as progress:
                    for idx in indices:
                        # Try to load forward flow from current frame to next
                        flow_file = flow_path / f"img{idx:03d}_to_img{idx+1:03d}.npy"
                        if os.path.exists(flow_file):
                            flow_data.append(np.load(flow_file))
                        else:
                            # No forward flow available for this frame (e.g., last frame)
                            flow_data.append(None)
                        cached_progress.update(f'cache_flow', step=1)
        
        # Load other observed data (image, normal, depth, etc.)
        for k, v in self.observed_data_dirs_dict.items():
            if k == 'flow':
                continue  # Already handled above
            observed_data_path = self.data_root / Path(v)
            if not os.path.exists(observed_data_path):
                Logger.print(f"observed_data path {observed_data_path} does not exist.")
                continue
            observed_data_file_names = sorted(os.listdir(observed_data_path))
            observed_data_file_names_split = [observed_data_file_names[i] for i in self.train_index] if split == "train" else [observed_data_file_names[i] for i in self.val_index]
            cached_progress = ProgressLogger(description='Loading cached observed_data', suffix='iters/s')
            cached_progress.add_task(f'cache_{k}', f'Loading {split} cached {k}', len(observed_data_file_names_split))
            with cached_progress.progress as progress:
                for idx, file in enumerate(observed_data_file_names_split):
                    if len(observed_data) <= idx:
                        observed_data.append({})
                    
                    file_path = observed_data_path / Path(file)
                    if file.endswith('.npy'):
                        observed_data[idx].update({k: np.load(file_path)})
                    elif file.endswith('.exr'):
                        # 对于 .exr 文件，存储文件路径字符串，稍后在 transform 中读取
                        observed_data[idx].update({k: str(file_path)})
                    elif file.endswith('png') or file.endswith('jpg') or file.endswith('JPG'):
                        observed_data[idx].update({k: Image.open(file_path)})
                    else:
                        Logger.print(f"File format {file} is not supported.")
                    cached_progress.update(f'cache_{k}', step=1)
        
        # Add flow data to observed_data
        if flow_data:
            for idx, flow in enumerate(flow_data):
                if idx < len(observed_data):
                    observed_data[idx]['flow'] = flow
        
        return observed_data
    
    def transform_observed_data(self, observed_data, split):

        cached_progress = ProgressLogger(description='transforming cached observed_data', suffix='iters/s')
        cached_progress.add_task(f'Transforming', f'Transforming {split} cached observed_data', len(observed_data))
        with cached_progress.progress as progress:
            for i in range(len(observed_data)):
                # Transform Image
                image = observed_data[i]['image']
                w, h = image.size
                image = image.resize((int(w * self.scale), int(h * self.scale)))
                image = np.array(image) / 255.
                if image.shape[2] == 4:
                    image = image[:, :, :3] * image[:, :, 3:4] + self.bg * (1 - image[:, :, 3:4])
                observed_data[i]['image'] = torch.from_numpy(np.array(image)).permute(2, 0, 1).float().clamp(0.0, 1.0)
                cached_progress.update(f'Transforming', step=1)

                # Transform Normal
                normal = observed_data[i].get('normal', None)
                if normal is not None:
                    w, h = normal.size
                    normal = normal.resize((int(w * self.scale), int(h * self.scale)))
                    # read as HWC [0,1]
                    n_arr = np.array(normal).astype(np.float32) / 255.0
                    # convert to [-1,1]
                    n = n_arr * 2.0 - 1.0

                    # 反转 Y、Z 轴（将第二、三通道取负）
                    n[..., 1] *= -1.0
                    n[..., 2] *= -1.0

                    # remap back to [0,1] and store as CHW
                    n = (n + 1.0) * 0.5
                    observed_data[i]['normal'] = torch.from_numpy(n).permute(2, 0, 1).float().clamp(0.0, 1.0)
                else:
                    observed_data[i]['normal'] = None

                # Transform Depth
                depth = observed_data[i]['depth']
                
                # 优先处理 .exr 格式（MoGe 的原始视差数据）
                if isinstance(depth, str) and depth.endswith('.exr'):
                    import OpenEXR
                    import Imath
                    
                    exr_file = OpenEXR.InputFile(depth)
                    header = exr_file.header()
                    channel_name = list(header['channels'].keys())[0]
                    
                    dw = header['dataWindow']
                    width = dw.max.x - dw.min.x + 1
                    height = dw.max.y - dw.min.y + 1
                    
                    pt = Imath.PixelType(Imath.PixelType.FLOAT)
                    channel_str = exr_file.channel(channel_name, pt)
                    d = np.frombuffer(channel_str, dtype=np.float32).reshape(height, width)
                    
                    # Resize if needed using PIL (convert to PIL then back)
                    if self.scale != 1.0:
                        pil_d = Image.fromarray(d, mode='F')
                        pil_d = pil_d.resize((int(width * self.scale), int(height * self.scale)), resample=Image.BILINEAR)
                        d = np.array(pil_d, dtype=np.float32)
                    
                    # MoGe .exr 存储的是真实深度（米），直接使用即可
                
                # If depth is a PIL Image and contains MoGe metadata (near/far), decode accordingly.
                elif isinstance(depth, Image.Image) and ('near' in depth.info or 'far' in depth.info):
                    # read metadata before resizing (PIL keeps info, but ensure we capture original values)
                    near = float(depth.info.get('near', 1e-5))
                    far = float(depth.info.get('far', near * 1000.0))
                    unit = float(depth.info.get('unit')) if 'unit' in depth.info else None
                    # resize using nearest neighbor to avoid interpolation artifacts on encoded values
                    depth_resized = depth.resize((int(depth.size[0] * self.scale), int(depth.size[1] * self.scale)), resample=Image.NEAREST)
                    arr = np.array(depth_resized)
                    # arr is expected to be uint16 encoded as MoGe: 0->unknown, 1~65534 normalized log, 65535->inf
                    arr = arr.astype(np.uint16)
                    mask_nan = (arr == 0)
                    mask_inf = (arr == 65535)
                    depth_norm = (arr.astype(np.float32) - 1) / 65533.0
                    d = (near ** (1.0 - depth_norm)) * (far ** depth_norm)
                    d[mask_nan] = np.nan
                    d[mask_inf] = np.inf
                else:
                    # Generic handling: may be numpy array or PIL image without MoGe metadata.
                    if isinstance(depth, np.ndarray):
                        d_arr = depth.astype(np.float32)
                        if d_arr.ndim == 3:
                            # Several formats possible: (1,H,W), (H,W,1), (H,W,3)
                            if d_arr.shape[0] == 1:
                                d_arr = d_arr[0]
                            elif d_arr.shape[-1] == 1:
                                d_arr = d_arr[..., 0]
                            else:
                                # If RGB, take first channel as depth (common encoding) — fallback
                                d_arr = d_arr[..., 0]
                        pil_d = Image.fromarray(d_arr)
                        pil_d = pil_d.resize((int(pil_d.size[0] * self.scale), int(pil_d.size[1] * self.scale)), resample=Image.NEAREST)
                        d = np.array(pil_d).astype(np.float32)
                    else:
                        # PIL Image without MoGe metadata
                        depth_resized = depth.resize((int(depth.size[0] * self.scale), int(depth.size[1] * self.scale)), resample=Image.NEAREST)
                        arr = np.array(depth_resized)
                        # if RGB-like image, take first channel as depth fallback
                        if arr.ndim == 3 and arr.shape[-1] > 1:
                            arr = arr[..., 0]
                        if arr.dtype == np.uint16:
                            # Treat as raw 16-bit depth: scale to [0,1]
                            d = arr.astype(np.float32) / 65535.0
                        elif arr.dtype == np.uint8:
                            # assume 8-bit depth; normalize to [0,1]
                            d = arr.astype(np.float32) / 255.0
                        else:
                            d = arr.astype(np.float32)

                # MoGe .exr 文件存储的是真实深度值（米），不需要做倒数转换
                # 直接使用原始深度数据
                valid = np.isfinite(d) & (d > 0)
                
                # store depth as [1,H,W]
                observed_data[i]['depth'] = torch.from_numpy(d[None]).float()

                # build depth mask: finite and >0
                observed_data[i]['depth_mask'] = torch.from_numpy(valid.astype(np.float32)[None])  # [1,H,W]
                
                # Transform Flow (forward optical flow)
                flow = observed_data[i].get('flow', None)
                if flow is not None:
                    # flow loaded from .npy is [2, H, W] or [H, W, 2]
                    # Check and normalize to [2, H, W]
                    if flow.shape[0] == 2:
                        # Already [2, H, W] - (u, v in pixels)
                        pass
                    elif flow.shape[-1] == 2:
                        # [H, W, 2] - convert to [2, H, W]
                        flow = np.transpose(flow, (2, 0, 1))
                    else:
                        raise ValueError(f"Unexpected flow shape: {flow.shape}")
                    
                    # Resize if needed
                    if self.scale != 1.0:
                        c, h_orig, w_orig = flow.shape
                        h_new, w_new = int(h_orig * self.scale), int(w_orig * self.scale)
                        
                        # Resize u and v channels separately and scale the flow values
                        flow_u = Image.fromarray(flow[0], mode='F')
                        flow_v = Image.fromarray(flow[1], mode='F')
                        
                        flow_u = flow_u.resize((w_new, h_new), resample=Image.BILINEAR)
                        flow_v = flow_v.resize((w_new, h_new), resample=Image.BILINEAR)
                        
                        flow_u = np.array(flow_u) * self.scale
                        flow_v = np.array(flow_v) * self.scale
                        
                        flow = np.stack([flow_u, flow_v], axis=0)
                    
                    # Store as [2, H, W] tensor
                    observed_data[i]['flow'] = torch.from_numpy(flow).float()
                else:
                    observed_data[i]['flow'] = None
        return observed_data
    
    def __getitem__(self, idx):
        """Override to add original_frame_id"""
        # 调用父类的__getitem__
        item = super().__getitem__(idx)
        # 🔧 添加原始帧编号
        item['original_frame_id'] = self.original_frame_indices[idx]
        return item
