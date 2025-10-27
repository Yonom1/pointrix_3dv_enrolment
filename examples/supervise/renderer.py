import torch
import msplat
import numpy as np

from pointrix.model.renderer.utils.renderer_utils import RenderFeatures
from pointrix.model.renderer.msplat import RENDERER_REGISTRY, MsplatRender, _project_points, _intrinsics_to_K


@RENDERER_REGISTRY.register()
class MsplatNormalRender(MsplatRender):
    """
    Point-based differentiable renderer (msplat backend) with RGB / Normal / Depth
    and optional Forward Optical Flow (i -> j).

    Extra (optional) kwargs to render_iter:
        - pair_extrinsic_matrix: [4,4] or [3,4] camera j extrinsics (w2c)
        - pair_intrinsic_params: [..] camera j intrinsics
    If both are provided, renderer will output:
        - out["flow_fwd"] : [2, H, W]  (u,v) in pixels.
    Renderer also returns:
        - out["depth"]    : [1, H, W]
        - out["normal"]   : [3, H, W] mapped to [0,1] for visualization
        - out["acc"]      : [1, H, W] accumulated alpha (coverage)
        - out["rgb"]      : [3, H, W]
    """

    def render_iter(self,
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
                    normals=None,
                    **kwargs) -> dict:

        device = position.device
        H, W = int(height), int(width)

        # -------------------------
        # 1) SH shading for color
        # -------------------------
        view_dir = (position - camera_center.repeat(position.shape[0], 1))
        view_dir = view_dir / view_dir.norm(dim=1, keepdim=True)
        rgb = msplat.compute_sh(shs.permute(0, 2, 1), view_dir)

        # -------------------------
        # 2) Project to camera i
        # -------------------------
        Ei = extrinsic_matrix[:3, :]
        (uv_i, depth) = msplat.project_point(
            position,
            intrinsic_params,
            Ei,
            W, H
        )
        visible = depth != 0

        # -------------------------
        # 3) Covariance, EWA setup
        # -------------------------
        cov3d = msplat.compute_cov3d(scaling, rotation, visible)
        (conic, radius, tiles_touched) = msplat.ewa_project(
            position,
            cov3d,
            intrinsic_params,
            Ei,
            uv_i,
            W,
            H,
            visible
        )

        # Depth ordering
        (gaussian_ids_sorted, tile_range) = msplat.sort_gaussian(
            uv_i, depth, W, H, radius, tiles_touched
        )

        # ------------------------------------------------------
        # 4) Optional: project to camera j for forward flow i->j
        # ------------------------------------------------------
        flow_feat = None  # per-Gaussian [N,2]
        pair_E = kwargs.get("pair_extrinsic_matrix", None)
        pair_K = kwargs.get("pair_intrinsic_params", None)
        if (pair_E is not None) and (pair_K is not None):
            # 🔧 FIX: 使用不裁剪的投影函数，避免视锥外的点被设为(0,0)
            # 这是无监督版本（pointrix/model/renderer/msplat.py）的正确做法
            Ei = extrinsic_matrix[:3, :]
            Ej = pair_E[:3, :]
            
            # 构建完整的K矩阵
            K_i = _intrinsics_to_K(W, H, intrinsic_params, device)
            K_j = _intrinsics_to_K(W, H, pair_K, device)
            
            # 使用不裁剪的投影函数计算两帧的uv坐标
            uv_i_unculled, _ = _project_points(K_i, Ei, position)
            uv_j_unculled, _ = _project_points(K_j, Ej, position)
            
            # Per-Gaussian pixel flow = uv_j - uv_i
            # 保留所有点的光流，包括视锥外的点
            flow_feat = (uv_j_unculled - uv_i_unculled)  # [N,2]

        # ----------------------------------------
        # 5) Pack features and alpha-blend (single pass)
        # ----------------------------------------
        # We always include RGB + Depth; Normal, Flow if provided
        if (normals is not None) and (flow_feat is not None):
            Render_Features = RenderFeatures(rgb=rgb, depth=depth, normal=normals, flow=flow_feat)
        elif (normals is not None):
            Render_Features = RenderFeatures(rgb=rgb, depth=depth, normal=normals)
        elif (flow_feat is not None):
            Render_Features = RenderFeatures(rgb=rgb, depth=depth, flow=flow_feat)
        else:
            Render_Features = RenderFeatures(rgb=rgb, depth=depth)

        render_features = Render_Features.combine()  # [N, C_feat]

        ndc = torch.zeros_like(uv_i, requires_grad=True)
        try:
            ndc.retain_grad()
        except Exception:
            raise ValueError("ndc does not have grad")

        blended = msplat.alpha_blending(
            uv_i, conic, opacity, render_features,
            gaussian_ids_sorted, tile_range,
            self.bg_color, W, H, ndc
        )
        rendered = Render_Features.split(blended)  # dict of images

        # -------------------------
        # Re-blend depth with scene-wise background depth
        # -------------------------
        # Use the maximum per-primitive depth as the far/background depth value so
        # that rendered depth visualizations treat background as far plane (consistent
        # with MsplatRender in the main codebase).
        if "depth" in rendered:
            try:
                # `depth` is per-primitive depth returned by msplat.project_point (N,1)
                depth_bg = float(depth.max().item())
                # If all depths are zero, fallback to a large constant
                if depth_bg == 0 or not np.isfinite(depth_bg):
                    depth_bg = float(getattr(self.cfg, "depth_bg_value", 1000.0))
            except Exception:
                depth_bg = float(getattr(self.cfg, "depth_bg_value", 1000.0))

            # Re-render depth only using depth feature and the depth_bg background
            try:
                rendered_depth = msplat.alpha_blending(
                    uv_i, conic, opacity, depth,
                    gaussian_ids_sorted, tile_range,
                    depth_bg, W, H, ndc
                )
                rendered["depth"] = rendered_depth
            except Exception:
                # If msplat re-blending fails for any reason, keep the original blended depth
                pass

        # ------------------------------------------------
        # 6) Optional second pass to get accumulated alpha
        # ------------------------------------------------
        # Use a single-chan feature of ones to get coverage/acc
        ones_feat = torch.ones((position.shape[0], 1), device=device, dtype=position.dtype)
        acc_img = msplat.alpha_blending(
            uv_i, conic, opacity, ones_feat,
            gaussian_ids_sorted, tile_range,
            0.0, W, H, ndc
        )  # [1,H,W]
        rendered["acc"] = acc_img

        # -------------------------
        # 7) Post-process normals
        # -------------------------
        if ("normal" in rendered):
            n = rendered["normal"]
            n = n / (n.norm(dim=0, keepdim=True) + 1e-8)  # unit vectors
            n = (n + 1.0) / 2.0                           # [-1,1] -> [0,1]
            rendered["normal"] = n

        # -------------------------
        # 8) Build top-level output
        # -------------------------
        out = {
            "rendered_features_split": rendered,
            "uv_points": ndc,
            "visibility": radius > 0,
            "radii": radius
        }

        # Promote commonly used maps to top-level
        if "rgb" in rendered:
            out["rgb"] = rendered["rgb"]
        if "normal" in rendered:
            out["normal"] = rendered["normal"]
        if "depth" in rendered:
            out["depth"] = rendered["depth"]
        if "acc" in rendered:
            out["acc"] = rendered["acc"]
        # Flow forward (i->j) if available
        if "flow" in rendered:
            out["flow_fwd"] = rendered["flow"]  # [2,H,W]

        return out
