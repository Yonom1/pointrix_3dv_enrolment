import os
import numpy as np
import torch
from rich.panel import Panel
from rich.table import Table

from .base_hook import HOOK_REGISTRY, Hook
from ..utils.visualize import visualize_depth, visualize_normal
from ..logger.writer import Logger, ProgressLogger
from third_party import flow_viz

_HAVE_FLOW_VIZ = True


@HOOK_REGISTRY.register()
class LogHook(Hook):
    """A hook to log the training and validation losses."""

    def __init__(self):
        self.ema_loss_for_log = 0.
        self.bar_info = {}
        self.losses_test = {"L1_loss": 0., "psnr": 0., "ssims": 0., "lpips": 0.}

    # 在 LogHook 类里加一个工具函数（放在类内，和其他方法同级）
    def _flow_to_vis(self, flow_tensor, H: int = None, W: int = None) -> np.ndarray:
        """
        将光流张量转成 HWC uint8 伪彩图。支持输入 shape:
        (2,H,W), (H,W,2), (B,2,H,W), (B,H,W,2), (H*W,2), (B,H*W,2)
        """
        # 统一成 torch.Tensor
        if not isinstance(flow_tensor, torch.Tensor):
            flow = torch.as_tensor(flow_tensor)
        else:
            flow = flow_tensor
        flow = flow.detach().cpu()

        # 去 batch 维：只可视化第一个
        if flow.dim() == 4:  # B x C/HW x H/W x C
            flow = flow[0]

        # 变成 H,W,2
        if flow.dim() == 3 and flow.shape[0] in (1, 2, 3) and flow.shape[1] > 8 and flow.shape[2] > 8:
            # CHW -> HWC
            flow = flow.permute(1, 2, 0).contiguous()
        elif flow.dim() == 3 and flow.shape[-1] in (2, 3):
            # 已是 HWC
            pass
        elif (
            flow.dim() == 3 and H is not None and W is not None and
            flow.shape[0] == H * W and flow.shape[1] in (2, 3)
        ):
            # (H*W, C) -> (H,W,C)
            flow = flow.view(H, W, flow.shape[1])
        elif (
            flow.dim() == 2 and H is not None and W is not None and
            flow.shape[0] == H * W and flow.shape[1] in (2, 3)
        ):
            flow = flow.view(H, W, flow.shape[1])
        else:
            # 尝试最后一招：如果是 (2,H,W)
            if flow.dim() == 3 and flow.shape[0] in (2, 3):
                flow = flow.permute(1, 2, 0).contiguous()
            else:
                raise ValueError(f"Unsupported flow shape: {tuple(flow.shape)}")

        f = flow.numpy()

        # 如果是两通道 (u,v)，用 flow_viz 或降级方案
        if f.shape[-1] == 2:
            if _HAVE_FLOW_VIZ:
                return flow_viz.flow_to_image(f)  # HWC uint8

            # 降级：u,v 归一化到 [0,255]，B 通道置 0
            u, v = f[..., 0], f[..., 1]

            def _norm(x):
                x = x - np.nanmin(x)
                rng = np.nanmax(x) - np.nanmin(x) + 1e-8
                return (255.0 * x / rng).astype(np.uint8)

            return np.stack([_norm(u), _norm(v), np.zeros_like(u, dtype=np.uint8)], axis=-1)

        # 如果是三通道，按 RGB 处理
        if f.shape[-1] == 3:
            if f.dtype != np.uint8:
                if f.max() <= 1.001:
                    f = (np.clip(f, 0, 1) * 255.0).astype(np.uint8)
                else:
                    f = np.clip(f, 0, 255).astype(np.uint8)
            return f

        raise ValueError(f"Last dim must be 2 or 3, got {f.shape[-1]}")

    def before_run(self, trainner) -> None:
        """
        some print operations before the training loop starts.

        Parameters
        ----------
        trainner : Trainer
            The trainer object.
        """
        Pointrix_logo = r"""
        _____        _         _          _ 
        | __ \      (_)       | |        (_)
        | |__) |___   _  _ __  | |_  _ __  _ __  __
        | ___// _ \ | || '_ \ | __|| '__|| |\ \/ /
        | |   | (_) || || | | || |_ | |   | | >  < 
        |_|    \___/ |_||_| |_| \__||_|   |_|/_/\_\
        A light-weight differentiable point-based rendering framework.
        """
        try:
            Logger.print(Panel(Pointrix_logo, title="Welcome to Pointrix", subtitle="Thank you"))
            Logger.log("The experiment name is {}".format(trainner.exp_dir))
        except AttributeError:
            Logger.print("ERROR!!..Please provide the exp_name in config file..")

    def before_train(self, trainner) -> None:
        """
        some operations before the training loop starts.

        Parameters
        ----------
        trainner : Trainer
            The trainer object.
        """
        self.progress_bar = ProgressLogger(description='training', suffix='iter/s')
        self.progress_bar.add_task("train", "Training Progress", trainner.cfg.max_steps, log_dict={})
        self.progress_bar.add_task(
            "validation", "Validation Progress",
            len(trainner.datapipeline.validation_dataset), log_dict={}
        )
        self.progress_bar.reset("validation", visible=False)
        self.progress_bar.start()

    def after_train_iter(self, trainner) -> None:
        """
        some operations after the training iteration ends.

        Parameters
        ----------
        trainner : Trainer
            The trainer object.
        """
        for param_group in trainner.optimizer.param_groups:
            name = param_group['name']
            if name == "point_cloud." + "position":
                pos_lr = param_group['lr']
                break

        log_dict = {
            "num_pt": len(trainner.model.point_cloud),
            "pos_lr": pos_lr
        }
        log_dict.update(trainner.loss_dict)

        for key, value in log_dict.items():
            if key == 'loss':
                self.ema_loss_for_log = 0.4 * value.item() + 0.6 * self.ema_loss_for_log
                self.bar_info.update({key: f"{self.ema_loss_for_log:.{7}f}"})

            if trainner.writer and key != "optimizer_params":
                trainner.writer.write_scalar(key, value, trainner.global_step)

        if trainner.global_step % trainner.cfg.bar_upd_interval == 0:
            self.bar_info.update({
                "num_pts": f"{len(trainner.model.point_cloud)}",
            })
            self.progress_bar.update(
                "train",
                step=trainner.cfg.bar_upd_interval,
                log=self.bar_info
            )

        iteration = trainner.global_step
        if trainner.cfg.enable_gui:
            if (
                iteration % trainner.gui.train_viewer_update_period_slider.value == 0
                and trainner.gui.need_update
            ):
                trainner.gui.update_point_cloud(trainner.model)
                trainner.gui.update()

    def before_val(self, trainner) -> None:
        """
        some operations before the validation loop starts.

        Parameters
        ----------
        trainner : Trainer
            The trainer object.
        """
        self.progress_bar.reset("validation", visible=True)
        # if trainner.model.training_camera_model.enable_training:
        #     # matplotlib poses visualization
        #     fig = visualize_camera(trainner.model.training_camera_model)
        #     trainner.writer.write_image("camera_poses", fig, trainner.global_step)

    def after_val_iter(self, trainner) -> None:
        self.progress_bar.update("validation", step=1)
        for key, value in trainner.metric_dict.items():
            if key in self.losses_test:
                self.losses_test[key] += value

        image_name = os.path.basename(trainner.metric_dict['rgb_file_name'])
        iteration = trainner.global_step

        if 'depth' in trainner.metric_dict:
            visual_depth = visualize_depth(
                trainner.metric_dict['depth'].squeeze(),
                tensorboard=True
            )
            # (debug image saving removed)
            trainner.writer.write_image(
                "test" + f"_view_{image_name}/depth",
                visual_depth,
                step=iteration
            )

        if 'normal' in trainner.metric_dict:
            normal_chw = trainner.metric_dict['normal'].squeeze()  # -> [3,H,W]
            normal_vis_hwc = visualize_normal(normal_chw)      # -> (H,W,3) uint8 (numpy)
            normal_vis_chw = torch.from_numpy(normal_vis_hwc.copy()).permute(2, 0, 1)  # [3,H,W] uint8
            trainner.writer.write_image(
                "test" + f"_view_{image_name}/normal",
                normal_vis_chw,
                step=iteration
            )

        # 在 after_val_iter 里把 flow 的写法换成可视化版本
        if 'flow' in trainner.metric_dict:
            try:
                # 从 metric_dict 推断 H/W
                H = W = None
                if 'images' in trainner.metric_dict and isinstance(trainner.metric_dict['images'], torch.Tensor):
                    H, W = trainner.metric_dict['images'].shape[-2:]
                elif 'gt_images' in trainner.metric_dict and isinstance(trainner.metric_dict['gt_images'], torch.Tensor):
                    H, W = trainner.metric_dict['gt_images'].shape[-2:]

                # 先得到 HWC uint8 的伪彩
                flow_vis_hwc = self._flow_to_vis(trainner.metric_dict['flow'], H=H, W=W)  # -> numpy HWC uint8

                # 🔧 关键：转换成 torch 的 CHW，再写入
                flow_vis_chw = torch.from_numpy(flow_vis_hwc.copy()).permute(2, 0, 1)  # [3,H,W], uint8
                # 如果你的 writer 需要 [0,1] float，可以改成：
                # flow_vis_chw = flow_vis_chw.float() / 255.0

                trainner.writer.write_image(
                    "test" + f"_view_{image_name}/flow",
                    flow_vis_chw,  # torch.Tensor, CHW
                    step=iteration
                )
            except Exception as e:
                from ..logger.writer import Logger as _L
                _L.log(e)

        trainner.writer.write_image(
            "test" + f"_view_{image_name}/render",
            trainner.metric_dict['images'].squeeze(),
            step=iteration
        )
        trainner.writer.write_image(
            "test" + f"_view_{image_name}/ground_truth",
            trainner.metric_dict['gt_images'].squeeze(),
            step=iteration
        )

    def after_val(self, trainner) -> None:
        log_info = f"[ITER {trainner.global_step}] Evaluating test:"
        table = Table(title=log_info)

        row_test = []
        for key in self.losses_test:
            self.losses_test[key] /= trainner.val_dataset_size
            trainner.writer.write_scalar(
                "test" + '/loss_viewpoint - ' + key,
                self.losses_test[key],
                trainner.global_step
            )
            log_info += f" {key} {self.losses_test[key]:.5f}"
            table.add_column(key, justify="right", style="cyan")
            row_test += [f"{self.losses_test[key]:.5f}"]

        table.add_row(*row_test)
        Logger.print('\n', table, '\n')

        for key in self.losses_test:
            self.losses_test[key] = 0.

        self.progress_bar.reset("validation", visible=False)

    def after_train(self, trainner) -> None:
        self.progress_bar.stop()

    def exception(self) -> None:
        self.progress_bar.stop()
