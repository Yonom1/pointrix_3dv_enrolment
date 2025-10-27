import torch
import torch.nn.functional as F
from dataclasses import dataclass, field
from pointrix.model.loss import l1_loss, ssim, psnr
from pointrix.utils.pose import unitquat_to_rotmat
from pointrix.model.base_model import BaseModel, MODEL_REGISTRY
from pointrix.model.camera import parse_camera_model


@MODEL_REGISTRY.register()
class NormalModel(BaseModel):
    @dataclass
    class Config(BaseModel.Config):
        """配置类，扩展BaseModel.Config"""
        lambda_depth: float = 0.1
        lambda_depth_grad: float = 0.5
        lambda_flow: float = 0.1
        depth_edge_k: float = 3.0
        flow_edge_k: float = 1.0  # 光流专用的边缘权重系数，比depth小
    
    cfg: Config
    
    def setup(self, datapipeline, device="cuda"):
        """Override setup to create all_camera_model for optical flow next-frame lookup"""
        # Call parent setup (creates point_cloud, training/validation camera models, renderer)
        super().setup(datapipeline, device)
        
        # 🔧 Create all_camera_model containing ALL 34 cameras (not split by train/val)
        # This is needed for optical flow rendering during validation:
        # - validation frames are [0, 8, 16, 24, 32] (non-consecutive)
        # - GT optical flow expects frame N → frame N+1 (physically consecutive, e.g., 0→1, 8→9)
        # - We need to access frame N+1 using original frame numbers, not dataset indices
        
        from pointrix.dataset.utils.dataprior import CamerasPrior
        
        # Get train and val datasets
        training_dataset = datapipeline.training_dataset
        val_dataset = datapipeline.validation_dataset
        
        # Merge train and val camera lists, then sort by filename
        train_cameras = training_dataset.camera_list  # Cameras from train split
        val_cameras = val_dataset.camera_list  # Cameras from val split
        
        # ⚠️  CRITICAL: camera.idx is NOT the frame number!
        # camera.idx is set during COLMAP traversal (before sorting)
        # The actual frame number is extracted from rgb_file_name
        # Example: image000.png -> frame 0, image008.png -> frame 8
        
        # Combine all cameras and sort by filename
        all_camera_list = train_cameras + val_cameras
        all_camera_list.sort(key=lambda c: c.rgb_file_name)
        
        # Now re-index cameras by their sorted position (which matches frame number)
        # This ensures all_camera_model[i] corresponds to frame i
        for new_idx, camera in enumerate(all_camera_list):
            camera.idx = new_idx
        
        # Create CamerasPrior from all cameras
        all_cameras_prior = CamerasPrior(all_camera_list)
        
        # Parse camera model with all cameras (not split by train/val)
        # Directly instantiate CameraModel instead of using parse_camera_model
        # to avoid the training/validation split logic
        from pointrix.model.camera import CAMERA_REGISTRY
        camera_model_class = CAMERA_REGISTRY.get(self.cfg.camera_model['name'])
        self.all_camera_model = camera_model_class(self.cfg.camera_model, all_cameras_prior)

    
    def forward(self, batch=None, training=True, render=True, iteration=None) -> dict:
        if iteration is not None:
            self.renderer.update_sh_degree(iteration)
        if batch is None:
            return {
                    "position": self.point_cloud.position,
                    "opacity": self.point_cloud.get_opacity,
                    "scaling": self.point_cloud.get_scaling,
                    "rotation": self.point_cloud.get_rotation,
                    "shs": self.point_cloud.get_shs,
                }
        frame_idx_list = [batch[i]["frame_idx"] for i in range(len(batch))]
        extrinsic_matrix = self.training_camera_model.extrinsic_matrices(frame_idx_list) \
            if training else self.validation_camera_model.extrinsic_matrices(frame_idx_list)
        intrinsic_params = self.training_camera_model.intrinsic_params(frame_idx_list) \
            if training else self.validation_camera_model.intrinsic_params(frame_idx_list)
        camera_center = self.training_camera_model.camera_centers(frame_idx_list) \
            if training else self.validation_camera_model.camera_centers(frame_idx_list)

        point_normal = self.get_normals
        projected_normal = self.process_normals(
            point_normal, camera_center, extrinsic_matrix)

        H = int(batch[0]['height'])
        W = int(batch[0]['width'])

        render_dict = {
            "extrinsic_matrix": extrinsic_matrix,
            "intrinsic_params": intrinsic_params,
            "camera_center": camera_center,
            "position": self.point_cloud.position,
            "opacity": self.point_cloud.get_opacity,
            "scaling": self.point_cloud.get_scaling,
            "rotation": self.point_cloud.get_rotation,
            "shs": self.point_cloud.get_shs,
            "normals": projected_normal,
            "height": H,
            "width": W
        }
        
        # Add next frame camera parameters for optical flow rendering
        # Check if this batch has forward flow (flow from frame i to i+1)
        if 'flow' in batch[0] and batch[0]['flow'] is not None:
            # 🔧 FIX: Use original_frame_id to look up physically consecutive next frame
            # Problem: validation frames [0,8,16,24,32] are non-consecutive
            # - frame_idx is dataset index: 0,1,2,3,4 for val
            # - original_frame_id is actual frame number: 0,8,16,24,32 for val
            # - GT optical flow: frame N → frame N+1 (e.g., 0→1, 8→9, 16→17)
            # - OLD BUG: Used frame_idx+1, which gave wrong frames during validation
            # - NEW FIX: Use original_frame_id+1 with all_camera_model
            
            # Get original frame ID (physical frame number in dataset)
            original_frame_id = batch[0].get('original_frame_id', None)
            
            if original_frame_id is not None:
                # Compute next frame ID (physically consecutive frame)
                next_original_id = original_frame_id + 1
                
                # Check if next frame exists (last frame has no next)
                # We have 34 frames: 0-33
                if next_original_id < 34:  # TODO: Make this dynamic
                    try:
                        # Use all_camera_model to access any frame by original ID
                        next_frame_idx_list = [next_original_id]
                        pair_extrinsic = self.all_camera_model.extrinsic_matrices(next_frame_idx_list)
                        pair_intrinsic = self.all_camera_model.intrinsic_params(next_frame_idx_list)
                        
                        # For batch_size=1, squeeze the batch dimension
                        if pair_extrinsic.shape[0] == 1:
                            render_dict["pair_extrinsic_matrix"] = pair_extrinsic.squeeze(0)
                        else:
                            render_dict["pair_extrinsic_matrix"] = pair_extrinsic
                            
                        if pair_intrinsic.shape[0] == 1:
                            render_dict["pair_intrinsic_params"] = pair_intrinsic.squeeze(0)
                        else:
                            render_dict["pair_intrinsic_params"] = pair_intrinsic
                            
                    except Exception as e:
                        # If lookup fails, skip flow rendering
                        print(f"Warning: Failed to get next frame {next_original_id}: {e}")
                        pass
            else:
                # Fallback to old behavior if original_frame_id not available
                # (e.g., when using old dataset without the new field)
                print("Warning: original_frame_id not found in batch, skipping flow")

        
        if render:
            render_results = self.renderer.render_batch(render_dict)
            return render_results
        return render_dict

    @property
    def get_normals(self):
        scaling = self.point_cloud.scaling.clone()
        normal_arg_min = torch.argmin(scaling, dim=-1)
        normal_each = F.one_hot(normal_arg_min, num_classes=3)
        normal_each = normal_each.float()

        rotatation_matrix = unitquat_to_rotmat(self.point_cloud.get_rotation)
        normal_each = torch.bmm(
            rotatation_matrix, normal_each.unsqueeze(-1)).squeeze(-1)

        normal_each = F.normalize(normal_each, dim=-1)
        return normal_each

    def process_normals(self, normals, camera_center, E):
        camera_center = camera_center.squeeze(0)
        E = E.squeeze(0)
        xyz = self.point_cloud.position
        direction = (camera_center.repeat(
            xyz.shape[0], 1).cuda().detach() - xyz.cuda().detach())
        direction = direction / direction.norm(dim=1, keepdim=True)
        dot_for_judge = torch.sum(direction*normals, dim=-1)
        normals[dot_for_judge < 0] = -normals[dot_for_judge < 0]
        w2c = E[:3, :3].cuda().float()
        normals_image = normals @ w2c.T
        return normals_image

    # ===================== 工具：Charbonnier / 梯度 / 边缘权重 / 对齐 =====================
    @staticmethod
    def _charbonnier(x, eps=1e-3):
        return torch.sqrt(x * x + eps * eps)

    @staticmethod
    def _grad_xy(x):
        # 返回与输入同形状的水平/垂直差分（右减左、下减上，边界零填充）
        gx = F.pad(x[:, :, :, 1:] - x[:, :, :, :-1], (0, 1, 0, 0))
        gy = F.pad(x[:, :, 1:, :] - x[:, :, :-1, :], (0, 0, 0, 1))
        return gx, gy

    @staticmethod
    def _edge_weight_from_rgb(rgb, k=3.0):
        # w = 1/(1+k*|∇I|)，与输入同形状
        gx = F.pad(rgb[:, :, :, 1:] - rgb[:, :, :, :-1], (0, 1, 0, 0)).abs().mean(1, keepdim=True)
        gy = F.pad(rgb[:, :, 1:, :] - rgb[:, :, :-1, :], (0, 0, 0, 1)).abs().mean(1, keepdim=True)
        grad_mag = gx + gy
        return 1.0 / (1.0 + k * grad_mag)

    @staticmethod
    def _align_scale_shift_to_prior(pred, prior, mask, eps=1e-8):
        """
        在 mask 内最小二乘求 a,b 使 a*pred + b ≈ prior。
        pred/prior/mask: [B,1,H,W]
        返回：aligned_pred, a, b
        """
        B = pred.shape[0]
        aligned = []
        a_list, b_list = [], []
        for b in range(B):
            m = (mask[b, 0] > 0)
            if m.sum() < 16:
                a = pred.new_tensor(1.0)
                bb = pred.new_tensor(0.0)
            else:
                r = pred[b, 0][m].view(-1)
                p = prior[b, 0][m].view(-1)
                N = r.numel()
                sr = r.sum(); sp = p.sum()
                srr = (r * r).sum()
                srp = (r * p).sum()
                denom = (N * srr - sr * sr + eps)
                a = (N * srp - sr * sp) / denom
                bb = (sp - a * sr) / N
            a_list.append(a.view(1, 1, 1, 1))
            b_list.append(bb.view(1, 1, 1, 1))
            aligned.append(a.view(1, 1, 1, 1) * pred[b:b+1] + bb.view(1, 1, 1, 1))
        a = torch.cat(a_list, 0)
        b = torch.cat(b_list, 0)
        aligned = torch.cat(aligned, 0)
        return aligned, a, b

    def get_loss_dict(self, render_results, batch, step=None) -> dict:
        loss = 0.0
        gt_images = torch.stack(
            [batch[i]["image"] for i in range(len(batch))],
            dim=0
        )
        normal_images = torch.stack(
            [batch[i]["normal"] for i in range(len(batch))],
            dim=0
        )
        L1_loss = l1_loss(render_results['rgb'], gt_images)
        ssim_loss = 1.0 - ssim(render_results['rgb'], gt_images)
        loss += (1.0 - self.cfg.lambda_ssim) * L1_loss
        loss += self.cfg.lambda_ssim * ssim_loss
        normal_loss = 0.0 * l1_loss(render_results['normal'], normal_images)
        loss += normal_loss

        # depth loss
        # --- 深度监督（尺度+平移对齐 + 值一致 + 梯度一致 + 边缘降权） ---
        depth_loss = torch.tensor(0.0, device=gt_images.device)

        w_depth = getattr(self.cfg, 'lambda_depth', 0.0)
        w_depth_grad = getattr(self.cfg, 'lambda_depth_grad', 0.5)
        edge_k = getattr(self.cfg, 'depth_edge_k', 3.0)

        if w_depth > 0:
            # 预测深度：优先 'depth'，没有就找 'expected_depth'
            pred_d = render_results.get('depth', None)
            if pred_d is None:
                pred_d = render_results.get('expected_depth', None)

            has_prior_depth = ('depth' in batch[0]) and ('depth_mask' in batch[0])
            if (pred_d is not None) and has_prior_depth:
                prior_d = torch.stack([batch[i]['depth'] for i in range(len(batch))], dim=0)            # [B,1,H,W]
                prior_mask = torch.stack([batch[i]['depth_mask'] for i in range(len(batch))], dim=0)    # [B,1,H,W]
                prior_mask = (prior_mask > 0).float()

                # 可选：与渲染 acc 联合做有效掩码
                alpha = render_results.get('alpha', None)
                if alpha is None:
                    alpha = render_results.get('acc', None)
                if alpha is not None:
                    prior_mask = prior_mask * (alpha > 0.3).float()

                # 与先验按最小二乘做尺度+平移对齐
                pred_d_aligned, _, _ = self._align_scale_shift_to_prior(pred_d, prior_d, prior_mask)

                # 边缘降权（用 GT RGB）
                w_edge = self._edge_weight_from_rgb(gt_images, k=edge_k)

                # 值一致（Charbonnier）
                diff = (pred_d_aligned - prior_d)
                l_val = self._charbonnier(diff)
                den = (prior_mask.sum() + 1e-6)
                l_val = (l_val * w_edge * prior_mask).sum() / den

                # 梯度一致
                gx_p, gy_p = self._grad_xy(pred_d_aligned)
                gx_q, gy_q = self._grad_xy(prior_d)
                l_grad_x = (self._charbonnier(gx_p - gx_q) * w_edge * prior_mask).sum() / den
                l_grad_y = (self._charbonnier(gy_p - gy_q) * w_edge * prior_mask).sum() / den
                l_grad = 0.5 * (l_grad_x + l_grad_y)

                depth_loss = l_val + w_depth_grad * l_grad

                loss += w_depth * depth_loss

        # --- 光流监督（Charbonnier + 边缘降权 + 稳健化改进） ---
        flow_loss = torch.tensor(0.0, device=gt_images.device)
        
        w_flow = getattr(self.cfg, 'lambda_flow', 0.1)
        
        if w_flow > 0:
            # 预测光流：render_batch返回的key是'flow'，不是'flow_fwd'
            pred_flow = render_results.get('flow', None)
            
            has_prior_flow = ('flow' in batch[0]) and (batch[0]['flow'] is not None)
            if (pred_flow is not None) and has_prior_flow:
                prior_flow = torch.stack([batch[i]['flow'] for i in range(len(batch))], dim=0)  # [B,2,H,W]
                
                # 归一化光流：除以图像对角线长度，使其尺度不变
                # 这样归一化后的flow范围大约在[-1, 1]之间，对于大小运动都适用
                H = pred_flow.shape[2]
                W = pred_flow.shape[3]
                diag = torch.sqrt(torch.tensor(W**2 + H**2, device=pred_flow.device, dtype=pred_flow.dtype))
                pred_flow_norm = pred_flow / diag
                prior_flow_norm = prior_flow / diag
                
                # 光流的有效掩码：非零流（某些方法会将无效区域设为0）
                # 注意：在归一化之前计算mask，避免数值太小
                flow_mag = torch.sqrt((prior_flow ** 2).sum(dim=1, keepdim=True))  # [B,1,H,W]
                flow_mask = (flow_mag > 0.5).float()  # 提高阈值，过滤掉小运动噪声
                
                # 可选：与渲染 acc 联合做有效掩码
                alpha = render_results.get('alpha', None)
                if alpha is None:
                    alpha = render_results.get('acc', None)
                if alpha is not None:
                    flow_mask = flow_mask * (alpha > 0.5).float()  # 提高阈值，只在高置信度区域计算
                
                # 动态边缘权重（用 GT RGB）- 使用更小的k值减少过度降权
                edge_k_flow = getattr(self.cfg, 'flow_edge_k', 1.0)  # 独立的edge_k参数
                w_edge = self._edge_weight_from_rgb(gt_images, k=edge_k_flow)
                
                # 值一致（Charbonnier）- 对 u 和 v 分别计算
                # 使用归一化后的flow计算loss，使用更大的eps提高稳健性
                diff = (pred_flow_norm - prior_flow_norm)  # [B,2,H,W]
                l_val = self._charbonnier(diff, eps=0.01)  # 增大eps，降低对小误差的敏感度
                
                den = (flow_mask.sum() + 1e-6)
                # 对两个通道求和
                l_val = (l_val * w_edge * flow_mask).sum() / den
                
                # 使用更稳健的统计量：可选使用中值或裁剪极端值
                # Clipping: 如果loss过大，说明可能是outlier或GT质量差
                flow_loss = torch.clamp(l_val, max=0.5)  # 限制单个样本的最大loss
                
                loss += w_flow * flow_loss

        loss_dict = {"loss": loss,
                     "L1_loss": L1_loss,
                     "ssim_loss": ssim_loss,
                    "normal_loss": normal_loss,
                    "depth_loss": depth_loss,
                    "flow_loss": flow_loss,
                    }
        return loss_dict

    @torch.no_grad()
    def get_metric_dict(self, render_results, batch) -> dict:
        gt_images = torch.clamp(torch.stack(
            [batch[i]["image"].to(self.device) for i in range(len(batch))],
            dim=0), 0.0, 1.0)
        rgb = torch.clamp(render_results['rgb'], 0.0, 1.0)
        L1_loss = l1_loss(rgb, gt_images).mean().double()
        psnr_test = psnr(rgb.squeeze(), gt_images.squeeze()).mean().double()
        ssims_test = ssim(rgb, gt_images, size_average=True).mean().item()
        lpips_vgg_test = self.lpips_func(rgb, gt_images).mean().item()
        metric_dict = {"L1_loss": L1_loss,
                       "psnr": psnr_test,
                       "ssims": ssims_test,
                       "lpips": lpips_vgg_test,
                       "gt_images": gt_images,
                       "images": rgb,
                       "rgb_file_name": batch[0]["camera"].rgb_file_name}

        if 'depth' in render_results:
            depth = render_results['depth']
            metric_dict['depth'] = depth

        # 如果 batch 中包含先验深度，则把它作为 depth_gt 传递给 metric_dict，供 hook 可视化
        if 'depth' in batch[0]:
            try:
                depth_gt = torch.stack([batch[i]['depth'] for i in range(len(batch))], dim=0).to(self.device)
                metric_dict['depth_gt'] = depth_gt
            except Exception:
                # 保持兼容：若无法堆叠（shape 不一致等），直接取第 0 个
                metric_dict['depth_gt'] = batch[0]['depth'].to(self.device)

        if 'depth_mask' in batch[0]:
            try:
                depth_mask = torch.stack([batch[i]['depth_mask'] for i in range(len(batch))], dim=0).to(self.device)
                metric_dict['depth_mask'] = depth_mask
            except Exception:
                metric_dict['depth_mask'] = batch[0]['depth_mask'].to(self.device)

        if 'normal' in render_results:
            normal = render_results['normal']
            metric_dict['normal'] = normal

        if 'normal' in batch[0]:
            normal = batch[0]['normal']
            metric_dict['normal_gt'] = normal

        # 光流可视化
        # Note: render_batch returns 'flow' not 'flow_fwd'
        if 'flow' in render_results:
            flow_pred = render_results['flow']
            metric_dict['flow'] = flow_pred
        
        if 'flow' in batch[0] and batch[0]['flow'] is not None:
            try:
                flow_gt = torch.stack([batch[i]['flow'] for i in range(len(batch))], dim=0).to(self.device)
                metric_dict['flow_gt'] = flow_gt
            except Exception:
                metric_dict['flow_gt'] = batch[0]['flow'].to(self.device)

        return metric_dict
