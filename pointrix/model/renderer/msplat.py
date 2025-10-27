import math
from dataclasses import dataclass
from typing import List

import torch
import msplat

from ...utils.base import BaseObject
from ...utils.registry import Registry
from .utils.renderer_utils import RenderFeatures

RENDERER_REGISTRY = Registry("RENDERER", modules=["pointrix.model.renderer"])


# =======================
# Helpers for Step 2
# =======================
def _intrinsics_to_K(width: int, height: int, intrinsic_params, device):
    """
    Accepts multiple formats and returns a (3,3) K on the right device.
    Supported:
    - len == 9 or 3x3: flattened K
    - len >= 4: (fx, fy, cx, cy, ...)
    - len == 2: (fovx, fovy) in radians
    - len == 1: (fov) in radians, assume square-ish pixels and derive fovy by aspect
    """
    if isinstance(intrinsic_params, torch.Tensor):
        vec = intrinsic_params.flatten().to(torch.float32).detach()
    else:
        vec = torch.tensor(intrinsic_params, dtype=torch.float32)
    n = vec.numel()

    # Case: full K provided (flatten)
    if n >= 9:
        K = vec[:9].reshape(3, 3)
        return K.to(device)

    # Case: fx, fy, cx, cy
    if n >= 4:
        fx, fy, cx, cy = vec[:4]
        K = torch.tensor(
            [[fx, 0., cx],
             [0., fy, cy],
             [0., 0., 1.]],
            dtype=torch.float32, device=device
        )
        return K

    # Case: fovx, fovy (radians)
    if n == 2:
        fovx, fovy = float(vec[0].item()), float(vec[1].item())
        fx = 0.5 * width / math.tan(0.5 * fovx)
        fy = 0.5 * height / math.tan(0.5 * fovy)
        cx = 0.5 * (width - 1)
        cy = 0.5 * (height - 1)
        return torch.tensor(
            [[fx, 0., cx],
             [0., fy, cy],
             [0., 0., 1.]],
            dtype=torch.float32, device=device
        )

    # Case: single fov (radians) -> derive the other by aspect ratio
    if n == 1:
        fovx = float(vec[0].item())
        aspect = float(width) / float(height)
        # derive fovy so that tan(fovy/2) = (H/W) * tan(fovx/2)
        fovy = 2.0 * math.atan((1.0 / max(aspect, 1e-6)) * math.tan(0.5 * fovx))
        fx = 0.5 * width / math.tan(0.5 * fovx)
        fy = 0.5 * height / math.tan(0.5 * fovy)
        cx = 0.5 * (width - 1)
        cy = 0.5 * (height - 1)
        return torch.tensor(
            [[fx, 0., cx],
             [0., fy, cy],
             [0., 0., 1.]],
            dtype=torch.float32, device=device
        )

    # Fallback: identity-ish K to avoid crash, but warn
    fx = fy = 0.5 * max(width, height)
    cx = 0.5 * (width - 1)
    cy = 0.5 * (height - 1)
    K = torch.tensor(
        [[fx, 0., cx],
         [0., fy, cy],
         [0., 0., 1.]],
        dtype=torch.float32, device=device
    )
    return K


def _quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """
    Convert quaternion to rotation matrix.
    Accepts (...,4) as (w,x,y,z) or (x,y,z,w); heuristically detect which is w.
    Returns (...,3,3).
    """
    q = q / (q.norm(dim=-1, keepdim=True) + 1e-9)
    use_last_as_w = (q[..., 3].abs() >= q[..., :3].abs().amax(dim=-1)).unsqueeze(-1)
    qw = torch.where(use_last_as_w, q[..., 3:4], q[..., 0:1])
    qx = torch.where(use_last_as_w, q[..., 0:1], q[..., 1:2])
    qy = torch.where(use_last_as_w, q[..., 1:2], q[..., 2:3])
    qz = torch.where(use_last_as_w, q[..., 2:3], q[..., 3:4])

    xx = qx * qx
    yy = qy * qy
    zz = qz * qz
    xy = qx * qy
    xz = qx * qz
    yz = qy * qz
    wx = qw * qx
    wy = qw * qy
    wz = qw * qz

    m00 = 1 - 2 * (yy + zz)
    m01 = 2 * (xy - wz)
    m02 = 2 * (xz + wy)
    m10 = 2 * (xy + wz)
    m11 = 1 - 2 * (xx + zz)
    m12 = 2 * (yz - wx)
    m20 = 2 * (xz - wy)
    m21 = 2 * (yz + wx)
    m22 = 1 - 2 * (xx + yy)

    R = torch.stack([
        torch.stack([m00, m01, m02], dim=-1),
        torch.stack([m10, m11, m12], dim=-1),
        torch.stack([m20, m21, m22], dim=-1)
    ], dim=-2)
    return R


def _project_points(K: torch.Tensor, Rt: torch.Tensor, Xw: torch.Tensor):
    """
    Project world points to pixel coordinates and depth using world->cam Rt and intrinsics K.
    K: (3,3), Rt: (3,4), Xw: (N,3)
    Returns: uv(N,2), z(N,1)
    """
    R = Rt[:3, :3]
    t = Rt[:3, 3:]
    Xc = (Xw @ R.T) + t.T

    z = Xc[..., 2:3].clamp(min=1e-8)
    x = Xc[..., 0:1] / z
    y = Xc[..., 1:2] / z

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = fx * x + cx
    v = fy * y + cy

    uv = torch.cat([u, v], dim=-1)
    return uv, z


def _gather_min_axis_unit(scales: torch.Tensor):
    """
    Given (N,3) anisotropic scales, return one-hot unit vector along argmin axis for each row.
    """
    idx = torch.argmin(scales, dim=-1)
    e = torch.zeros_like(scales)
    e.scatter_(-1, idx.unsqueeze(-1), 1.0)
    return e


# =======================
# Renderer
# =======================
@RENDERER_REGISTRY.register()
class MsplatRender(BaseObject):
    """
    A class for rendering point clouds using msplat.
    """

    @dataclass
    class Config:
        """
        Parameters
        ----------
        update_sh_iter : int
            Iteration period to increase SH degree.
        max_sh_degree : int
            Maximum SH degree.
        render_depth : bool
            Whether to render depth.
        render_normal : bool
            Whether to render normal.
        render_flow : bool
            Whether to render optical flow to the next view.
        depth_bg_value : float
            Background value for depth rendering (far plane distance).
            Default 1000.0 represents far background regions.
        normal_anisotropy_tau : float
            Threshold for anisotropy ratio (smax/smin) to filter isotropic Gaussians.
            Only used if anisotropy gating is enabled in code.
        normal_anisotropy_k : float
            Slope of sigmoid function for anisotropy gating.
            Only used if anisotropy gating is enabled in code.
        """
        update_sh_iter: int = 1000
        max_sh_degree: int = 3
        render_depth: bool = False
        render_normal: bool = False
        render_flow: bool = False
        depth_bg_value: float = 1000.0
        normal_anisotropy_tau: float = 1.5
        normal_anisotropy_k: float = 4.0

    cfg: Config

    def setup(self, white_bg, device, **kwargs):
        """
        Setup the renderer.

        Parameters
        ----------
        white_bg : bool
            Whether the background is white.
        device : str
            The device used in the pipeline.
        """
        self.sh_degree = 0
        self.device = device
        super().setup(white_bg, device, **kwargs)
        self.bg_color = 1. if white_bg else 0.

    def render_iter(
        self,
        height,
        width,
        extrinsic_matrix,
        intrinsic_params,
        camera_center,
        position,
        opacity,
        scaling,
        rotation,
        shs,
        **kwargs
    ) -> dict:
        """
        Render the point cloud for one iteration

        Parameters
        ----------
        height : int
            The height of the image.
        width : int
            The width of the image.
        extrinsic_matrix : torch.Tensor
            The extrinsic matrix.
        intrinsic_params : list
            The intrinsic parameters.
        camera_center : torch.Tensor
            The camera center.
        position : torch.Tensor
            The position of the point cloud.
        opacity : torch.Tensor
            The opacity of the point cloud.
        scaling : torch.Tensor
            The scaling of the point cloud.
        rotation : torch.Tensor
            The rotation of the point cloud.
        shs : torch.Tensor
            The spherical harmonics.

        Returns
        -------
        dict
            The rendered point cloud.
        """
        device = position.device

        # View directions per-primitive for SH
        direction = (position.cuda() - camera_center.repeat(position.shape[0], 1).cuda())
        direction = direction / (direction.norm(dim=1, keepdim=True))

        # SH warm-up
        sh_coeff = shs.permute(0, 2, 1)  # (N, 3, (deg+1)^2)
        sh_mask = torch.zeros_like(sh_coeff)
        sh_mask[..., :(self.sh_degree + 1) ** 2] = 1.0
        # NOTE: compute_sh is not sh2rgb
        rgb = msplat.compute_sh(sh_coeff * sh_mask, direction)
        rgb = (rgb + 0.5).clamp(min=0.0)

        extrinsic_matrix = extrinsic_matrix[:3, :]
        uv, depth_zbuf = msplat.project_point(
            position, intrinsic_params, extrinsic_matrix, width, height, nearest=0.2
        )
        visible = depth_zbuf != 0

        # cov in 3D then project to screen footprint
        cov3d = msplat.compute_cov3d(scaling, rotation, visible)
        conic, radius, tiles_touched = msplat.ewa_project(
            position, cov3d, intrinsic_params, extrinsic_matrix, uv, width, height, visible
        )

        # per-tile depth sort (returns ids & ranges)
        gaussian_ids_sorted, tile_range = msplat.sort_gaussian(
            uv, depth_zbuf, width, height, radius, tiles_touched
        )

        # =========================
        # Step2: build per-primitive features
        # =========================
        H = int(height)
        W = int(width)

        # 1) intrinsics from fovx/fovy (assumed in intrinsic_params[0/1])
        # If your pipeline already provides K, replace this with it.
        K_cur = _intrinsics_to_K(W, H, intrinsic_params, device)

        # 2) current world->cam Rt and split R,t
        Rt_cur = extrinsic_matrix  # (3,4)
        R_cur = Rt_cur[:3, :3]
        t_cur = Rt_cur[:3, 3]

        # 3) depth feature (N,1): z in current camera
        Xw = position
        Xc = (Xw @ R_cur.T) + t_cur
        depth_feat = Xc[:, 2:3]

        # 4) normal feature (N,3): R_gauss * e_min, then to cam and normalize
        # ===== 改后版本（只在你已有代码基础上追加 10 来行）=====
        normal_feat = None
        if self.cfg.render_normal:
            rot = rotation
            if rot.shape[-1] == 4:
                R_gauss = _quat_to_matrix(rot.reshape(-1, 4)).reshape(*rot.shape[:-1], 3, 3)
            elif rot.shape[-2:] == (3, 3):
                R_gauss = rot
            else:
                raise ValueError(f"Unsupported rotation shape: {rot.shape}")

            e_min = _gather_min_axis_unit(scaling).to(R_gauss.dtype)
            n_world = torch.matmul(R_gauss, e_min.unsqueeze(-1)).squeeze(-1)

            # world -> cam
            n_cam = torch.matmul(n_world, R_cur.T)
            n_cam = n_cam / (n_cam.norm(dim=-1, keepdim=True) + 1e-8)
            if n_cam.dim() == 3 and n_cam.shape[0] == 1:
                n_cam = n_cam.squeeze(0)

            # ---------- 各向异性门控（可选，根据需要启用） ----------
            # 如果需要抑制球形高斯的法线贡献，取消下面的注释：
            # smax, _ = scaling.max(dim=-1)
            # smin, _ = scaling.min(dim=-1)
            # ratio = (smax + 1e-8) / (smin + 1e-8)
            # tau = getattr(self.cfg, "normal_anisotropy_tau", 1.5)
            # k = getattr(self.cfg, "normal_anisotropy_k", 4.0)
            # w = torch.sigmoid(k * (ratio - tau)).unsqueeze(-1).to(n_cam.dtype)
            # n_cam = n_cam * w
            # ----------------------------------------------

            # === 关键新增：统一“朝向相机” ===
            # camera_center: (3,) ；position: (N,3)
            v_cam = (
                camera_center.repeat(position.shape[0], 1).to(n_cam.dtype).to(n_cam.device) - position
            )
            v_cam = v_cam / (v_cam.norm(dim=-1, keepdim=True) + 1e-8)

            # 若 n_cam 与 v_cam 夹角为钝角（点乘<0），就把法线翻转
            sign = torch.sign((n_cam * v_cam).sum(dim=-1, keepdim=True) + 1e-12)
            n_cam = n_cam * sign

            # （可选）与某些 GT 对齐：翻转 Y 或 Z 轴
            n_cam[:, 1] = -n_cam[:, 1]
            n_cam[:, 2] = -n_cam[:, 2]

            normal_feat = n_cam

        # 5) flow feature (N,2): uv(next) - uv(cur), if next Rt is provided
        flow_feat = None
        Rt_nxt = kwargs.get("extrinsic_matrix_next", None)
        if self.cfg.render_flow and (Rt_nxt is not None):
            Rt_nxt = Rt_nxt[:3, :]  # ensure (3,4)
            K_nxt = _intrinsics_to_K(W, H, intrinsic_params, device)
            uv_cur, _ = _project_points(K_cur, Rt_cur, Xw)
            uv_nxt, _ = _project_points(K_nxt, Rt_nxt, Xw)
            flow_feat = uv_nxt - uv_cur

        # 6) pack features into RenderFeatures for alpha compositing
        # 关键改进：为每个特征单独设置合适的背景值
        ndc = torch.zeros_like(uv, requires_grad=True)
        ndc.retain_grad()
        
        rendered_features_split = {}
        
        # 渲染RGB（使用原背景色）
        rendered_rgb = msplat.alpha_blending(
            uv, conic, opacity, rgb,
            gaussian_ids_sorted, tile_range,
            self.bg_color, width, height, ndc
        )
        rendered_features_split["rgb"] = rendered_rgb
        
        # 渲染深度（背景设为当前场景的最大深度，表示远平面）
        if self.cfg.render_depth:
            # 使用场景中的最大深度作为背景值，这样可视化时更合理
            depth_bg = depth_feat.max().item()  # 最大深度的作为背景
            rendered_depth = msplat.alpha_blending(
                uv, conic, opacity, depth_feat,
                gaussian_ids_sorted, tile_range,
                depth_bg, width, height, ndc
            )
            rendered_features_split["depth"] = rendered_depth
        
        # 渲染法线（背景设为0，表示没有法线信息）
        if self.cfg.render_normal and (normal_feat is not None):
            normal_bg = 0.0  # 背景法线为0，可视化时会显示为灰色
            rendered_normal = msplat.alpha_blending(
                uv, conic, opacity, normal_feat,
                gaussian_ids_sorted, tile_range,
                normal_bg, width, height, ndc
            )
            rendered_features_split["normal"] = rendered_normal
        
        # 渲染光流（背景设为0）
        if self.cfg.render_flow and (flow_feat is not None):
            flow_bg = 0.0  # 背景光流为0
            rendered_flow = msplat.alpha_blending(
                uv, conic, opacity, flow_feat,
                gaussian_ids_sorted, tile_range,
                flow_bg, width, height, ndc
            )
            rendered_features_split["flow"] = rendered_flow

        return {
            "rendered_features_split": rendered_features_split,
            "uv_points": ndc,
            "visibility": radius > 0,
            "radii": radius
        }

    def render_batch(self, render_dict: dict) -> dict:
        rendered_features = {}
        uv_points = []
        visibilitys = []
        radii = []

        batched_render_keys = ["extrinsic_matrix", "camera_center"]

        # ✅ 从 render_dict 里拿到 H、W（你的 render_iter 就是用它们）
        H = int(render_dict["height"])
        W = int(render_dict["width"])

        num_views = render_dict['extrinsic_matrix'].shape[0]
        for i in range(num_views):
            render_iter_dict = {}
            for key in render_dict.keys():
                if key not in batched_render_keys:
                    render_iter_dict[key] = render_dict[key]
                else:
                    render_iter_dict[key] = render_dict[key][i, ...]

            if self.cfg.render_flow:
                # If a batched 'extrinsic_matrix_next' is provided, pick the per-view matrix.
                if "extrinsic_matrix_next" in render_dict:
                    emn = render_dict["extrinsic_matrix_next"]
                    if isinstance(emn, torch.Tensor) and emn.ndim == 3 and emn.shape[0] == num_views:
                        render_iter_dict["extrinsic_matrix_next"] = emn[i, ...]
                    else:
                        # allow passing either a single 4x4 or other formats
                        render_iter_dict["extrinsic_matrix_next"] = emn
                elif i + 1 < num_views:
                    render_iter_dict["extrinsic_matrix_next"] = render_dict["extrinsic_matrix"][i + 1, ...]

            render_results = self.render_iter(**render_iter_dict)

            for feature_name in render_results["rendered_features_split"].keys():
                if feature_name not in rendered_features:
                    rendered_features[feature_name] = []
                rendered_features[feature_name].append(
                    render_results["rendered_features_split"][feature_name]
                )

            uv_points.append(render_results["uv_points"])
            visibilitys.append(render_results["visibility"].unsqueeze(0))
            radii.append(render_results["radii"].unsqueeze(0))

        # 先把每个 feature 按视角堆成 (V, ?)
        for feature_name in rendered_features.keys():
            rendered_features[feature_name] = torch.stack(rendered_features[feature_name], dim=0)

        # 🔧 新增①：如果是 (V, H*W, C) 就还原成 (V, H, W, C)
        for feature_name, feat in list(rendered_features.items()):
            if feat.ndim == 3:
                V, HW, C = feat.shape
                if HW == H * W:
                    rendered_features[feature_name] = feat.view(V, H, W, C)

        # 🔧 新增②：统一把 (V, H, W, C) 变成 (V, C, H, W)，便于和 GT 做 L1/PSNR
        for feature_name, feat in list(rendered_features.items()):
            if feat.ndim == 4 and feat.shape[-1] in (1, 2, 3):
                rendered_features[feature_name] = feat.permute(0, 3, 1, 2).contiguous()

        return {
            **rendered_features,
            "uv_points": uv_points,
            "visibility": torch.cat(visibilitys).any(dim=0),
            "radii": torch.cat(radii, 0).max(dim=0).values
        }

    def update_sh_degree(self, step):
        if step % self.cfg.update_sh_iter == 0:
            if self.sh_degree < self.cfg.max_sh_degree:
                self.sh_degree += 1

    def load_state_dict(self, state_dict):
        self.sh_degree = state_dict["sh_degree"]

    def state_dict(self):
        return {"sh_degree": self.sh_degree}
