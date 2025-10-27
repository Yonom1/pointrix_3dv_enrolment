import torch
import numpy as np

def depth_to_vis(
    depth_tensor: torch.Tensor,
    mask: torch.Tensor = None,
    invert: bool = True,
    percentile: tuple = (2.0, 98.0),
) -> torch.Tensor:
    """
    Standalone depth -> 3xHxW visualization. Mirrors logic used in hook._depth_to_vis.
    """
    d = depth_tensor

    # normalize shape to [1,H,W]
    if d.dim() == 4:
        if d.shape[1] == 1:
            d = d[0]
        else:
            d = d[0:1]
    elif d.dim() == 3:
        if d.shape[0] == 1:
            pass
        else:
            d = d[:1]
    elif d.dim() == 2:
        d = d.unsqueeze(0)
    else:
        raise ValueError(f"Unsupported depth shape: {tuple(d.shape)}")

    d = d.float()
    H, W = d.shape[-2], d.shape[-1]

    valid = torch.isfinite(d) & (d > 0)

    if mask is not None:
        m = mask
        if m.dim() == 4:
            m = m[0]
        if m.dim() == 2:
            m = m.unsqueeze(0)
        if m.shape != d.shape:
            m = torch.nn.functional.interpolate(m.unsqueeze(0), size=(H, W), mode="nearest").squeeze(0)
        valid = valid & (m > 0.5)

    if valid.sum() == 0:
        return torch.zeros(3, H, W, dtype=torch.float32)

    v = d[valid]

    lo, hi = percentile
    lo = float(max(0.0, min(100.0, lo)))
    hi = float(max(0.0, min(100.0, hi)))
    if hi < lo:
        lo, hi = hi, lo

    v_sorted = torch.sort(v.flatten())[0]
    i_lo = int((lo / 100.0) * (v_sorted.numel() - 1))
    i_hi = int((hi / 100.0) * (v_sorted.numel() - 1))
    vmin = v_sorted[i_lo]
    vmax = v_sorted[i_hi]
    if vmax <= vmin:
        vmax = vmin + 1e-6

    x = (d - vmin) / (vmax - vmin)
    x = x.clamp(0.0, 1.0)
    if invert:
        x = 1.0 - x

    x[~valid] = 0.0

    # Try to use local MoGe style colorizer if available
    try:
        from pointrix.utils.moge_vis import colorize_depth

        d_raw = d.squeeze(0).cpu().numpy()
        valid_mask_np = valid.squeeze(0).cpu().numpy()
        colored = colorize_depth(d_raw, mask=valid_mask_np, normalize=True, cmap='Spectral')
        img_t = torch.from_numpy(colored).permute(2, 0, 1).float() / 255.0
        return img_t
    except Exception:
        # fallback to matplotlib turbo/viridis mapping on normalized x
        try:
            import matplotlib.pyplot as _plt
            cmap = _plt.get_cmap('turbo')
        except Exception:
            import matplotlib.pyplot as _plt
            cmap = _plt.get_cmap('viridis')
        xn = x.squeeze(0).cpu().numpy()
        rgba = cmap(xn)
        rgb = (rgba[..., :3] * 255.0).astype(np.uint8)
        img_t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        return img_t
