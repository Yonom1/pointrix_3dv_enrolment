import os
import torch
import numpy as np

from pointrix.hook.log_hook import LogHook
from pointrix.logger.writer import Logger
from pointrix.hook.base_hook import HOOK_REGISTRY
from pointrix.utils.visualize import visualize_flow


# ---------------------- 工具函数 ----------------------
def _take_first_image(x: torch.Tensor) -> torch.Tensor:
    """从 [B,C,H,W] / [C,H,W] 中安全取出单张 CxHxW。"""
    if x.dim() == 4:
        x = x[0]
    if x.dim() != 3:
        raise ValueError(f"Expect 3D tensor (C,H,W) after take_first, got {tuple(x.shape)}")
    return x


def _as_chw01_3c(img: torch.Tensor) -> torch.Tensor:
    """将输入（可能是 1×H×W 或 3×H×W 或 H×W）规范到 3×H×W、float32、CPU，范围裁剪 [0,1]。"""
    t = img
    if t.dim() == 2:  # H×W
        t = t.unsqueeze(0)  # 1×H×W
    if t.dim() != 3:
        raise ValueError(f"Expect 2D/3D tensor, got {tuple(t.shape)}")  # [C,H,W]

    if t.shape[0] == 1:
        t = t.repeat(3, 1, 1)
    elif t.shape[0] != 3:
        # 若是奇怪通道数，尝试取前 3 个
        t = t[:3, :, :]
        if t.shape[0] == 1:
            t = t.repeat(3, 1, 1)

    t = t.float().clamp(0.0, 1.0).detach().cpu()
    return t


def _depth_to_vis(
    depth_tensor: torch.Tensor,
    mask: torch.Tensor = None,
    invert: bool = True,
    percentile: tuple = (2.0, 98.0),
    use_disp: bool = True,
) -> torch.Tensor:
    """
    将深度张量转为 3xHxW 可视化图（0-1）。支持输入：
    [B,1,H,W] / [1,H,W] / [H,W] / [B,H,W]
    
    使用 MoGe 的深度可视化逻辑：
    - 将深度转换为视差 (disparity = 1/depth)
    - 使用视差的分位数进行归一化
    - 映射到 Spectral colormap
    """
    from pointrix.utils.moge_vis import colorize_depth
    
    d = depth_tensor

    # 规范到 [1,H,W]
    if d.dim() == 4:
        if d.shape[1] == 1:
            d = d[0]  # -> [1,H,W]
        else:
            d = d[0:1]  # 取第 1 通道
    elif d.dim() == 3:
        if d.shape[0] == 1:  # [1,H,W]
            pass
        else:  # [C,H,W]（不期望），取第 1 通道
            d = d[:1]
    elif d.dim() == 2:
        d = d.unsqueeze(0)
    else:
        raise ValueError(f"Unsupported depth shape: {tuple(d.shape)}")

    d = d.float()
    H, W = d.shape[-2], d.shape[-1]

    # 转换为 numpy 进行处理
    d_np = d.squeeze(0).cpu().numpy()  # [H,W]
    
    # 处理 mask
    mask_np = None
    if mask is not None:
        m = mask
        if m.dim() == 4:
            m = m[0]
        if m.dim() == 2:
            m = m.unsqueeze(0)
        if m.shape != d.shape:
            m = torch.nn.functional.interpolate(m.unsqueeze(0), size=(H, W), mode="nearest").squeeze(0)
        mask_np = (m.squeeze(0).cpu().numpy() > 0.5)
    
    # 根据 use_disp 决定使用哪种可视化：
    # - use_disp=True: 按 MoGe 的视差逻辑 (1/depth -> quantile normalize -> colormap)
    # - use_disp=False: 直接对深度做仿射/线性归一再 colormap（不取倒数）

        colored = colorize_depth(d_np, mask=mask_np, normalize=True, cmap='Spectral')


    # colored 是 HxWx3 uint8，转换为 CHW float [0,1]
    img_t = torch.from_numpy(colored).permute(2, 0, 1).float() / 255.0
    
    return img_t


def _acc_to_vis(acc_tensor: torch.Tensor) -> torch.Tensor:
    """将 acc / alpha / opacity accumulation 可视化为 3×H×W 的灰度图（0-1）。支持输入：[B,1,H,W] / [1,H,W] / [H,W] / [B,H,W]"""
    a = acc_tensor
    if a.dim() == 4:
        if a.shape[1] == 1:
            a = a[0]
        else:
            a = a[0:1]
    elif a.dim() == 3:
        if a.shape[0] == 1:
            pass
        else:
            a = a[:1]
    elif a.dim() == 2:
        a = a.unsqueeze(0)
    else:
        raise ValueError(f"Unsupported acc shape: {tuple(a.shape)}")

    a = a.float()
    a = torch.nan_to_num(a, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    vis = _as_chw01_3c(a)
    return vis


@HOOK_REGISTRY.register()
class NormalLogHook(LogHook):
    def after_val_iter(self, trainner) -> None:
        self.progress_bar.update("validation", step=1)

        # 累加测试指标（若存在）
        for key, value in trainner.metric_dict.items():
            if key in self.losses_test:
                self.losses_test[key] += value

        image_name = os.path.basename(trainner.metric_dict['rgb_file_name'])
        iteration = trainner.global_step
        tag_prefix = "test" + f"_view_{image_name}"

        # ---------- 深度（预测） ----------
        if 'depth' in trainner.metric_dict:
            d = trainner.metric_dict['depth']  # 可能是 [B,1,H,W] / [1,H,W] / [H,W]
            m = trainner.metric_dict.get('depth_mask', None)
            visual_depth = _depth_to_vis(d, mask=m, invert=True, percentile=(2.0, 98.0))
            # (debug image saving removed)
            trainner.writer.write_image(f"{tag_prefix}/depth", visual_depth, step=iteration)

        # ---------- 深度（先验 / GT） ----------
        if 'depth_gt' in trainner.metric_dict:
            dg = trainner.metric_dict['depth_gt']
            mg = trainner.metric_dict.get('depth_mask', None)  # 有些 pipeline 共用同一个 mask
            # GT 现在是真实深度（dataset 已将视差转为深度），使用 colorize_depth（会做 1/depth）
            visual_dg = _depth_to_vis(dg, mask=mg, invert=True, percentile=(2.0, 98.0), use_disp=True)
            trainner.writer.write_image(f"{tag_prefix}/depth_gt", visual_dg, step=iteration)

        # ---------- 累积 alpha/acc（如果存在） ----------
        for acc_key in ('acc', 'alpha', 'opacity'):
            if acc_key in trainner.metric_dict:
                acc = trainner.metric_dict[acc_key]
                vis_acc = _acc_to_vis(acc)
                trainner.writer.write_image(f"{tag_prefix}/{acc_key}", vis_acc, step=iteration)
                break  # 只写一个

        # ---------- RGB ----------
        try:
            render_img = _take_first_image(trainner.metric_dict['images'])
        except Exception:
            render_img = trainner.metric_dict['images'].squeeze(0)
        trainner.writer.write_image(f"{tag_prefix}/render", render_img, step=iteration)

        try:
            gt_img = _take_first_image(trainner.metric_dict['gt_images'])
        except Exception:
            gt_img = trainner.metric_dict['gt_images'].squeeze(0)
        trainner.writer.write_image(f"{tag_prefix}/ground_truth", gt_img, step=iteration)

        # ---------- 法线（如果存在） ----------
        if 'normal' in trainner.metric_dict:
            n = trainner.metric_dict['normal']
            n = _take_first_image(n).clamp(0.0, 1.0).detach().cpu()
            trainner.writer.write_image(f"{tag_prefix}/normal", n, step=iteration)

        if 'normal_gt' in trainner.metric_dict:
            ng = trainner.metric_dict['normal_gt']
            ng = _take_first_image(ng).clamp(0.0, 1.0).detach().cpu()
            trainner.writer.write_image(f"{tag_prefix}/normal_gt", ng, step=iteration)

        # ---------- 光流（预测） ----------
        if 'flow' in trainner.metric_dict:
            flow_pred = trainner.metric_dict['flow']  # [B,2,H,W] or [2,H,W]
            flow_pred = _take_first_image(flow_pred)  # [2,H,W]
            
            # Convert to numpy for visualization
            flow_np = flow_pred.detach().cpu().numpy()  # [2,H,W]
            
            # visualize_flow expects [2,H,W] and returns [H,W,3] uint8
            flow_vis = visualize_flow(flow_np, clip_flow=None, convert_to_bgr=False)
            
            # Convert to torch tensor [3,H,W] and normalize to [0,1]
            flow_vis_tensor = torch.from_numpy(flow_vis).permute(2, 0, 1).float() / 255.0
            trainner.writer.write_image(f"{tag_prefix}/flow", flow_vis_tensor, step=iteration)

        # ---------- 光流（GT） ----------
        if 'flow_gt' in trainner.metric_dict:
            flow_gt = trainner.metric_dict['flow_gt']  # [B,2,H,W] or [2,H,W]
            flow_gt = _take_first_image(flow_gt)  # [2,H,W]
            
            # Convert to numpy for visualization
            flow_np = flow_gt.detach().cpu().numpy()  # [2,H,W]
            
            # visualize_flow expects [2,H,W] and returns [H,W,3] uint8
            flow_vis = visualize_flow(flow_np, clip_flow=None, convert_to_bgr=False)
            
            # Convert to torch tensor [3,H,W] and normalize to [0,1]
            flow_vis_tensor = torch.from_numpy(flow_vis).permute(2, 0, 1).float() / 255.0
            trainner.writer.write_image(f"{tag_prefix}/flow_gt", flow_vis_tensor, step=iteration)
