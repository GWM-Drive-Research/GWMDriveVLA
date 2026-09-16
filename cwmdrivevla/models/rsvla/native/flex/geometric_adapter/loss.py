import torch
import torch.nn as nn
import torch.nn.functional as F

def _as_4d(x: torch.Tensor) -> torch.Tensor:
    """
    Ensure tensor is (B, 1, H, W).

    Supported common layouts:
    - (B, H, W) -> (B, 1, H, W)
    - (B, 1, H, W) -> itself
    - (B, H, W, 1) -> permute to (B, 1, H, W)
    - (B, S, H, W, 1) with S=1 -> squeeze S then permute to (B, 1, H, W)
    """
    if not torch.is_tensor(x):
        raise TypeError(f"Expected torch.Tensor, got {type(x)}")

    # (B, S, H, W, 1) -> squeeze S then handle channel-last
    if x.dim() == 5:
        # Most common for our DPT path: (B, S=1, H, W, 1)
        if x.shape[1] == 1:
            x = x[:, 0]  # (B, H, W, 1)
        elif x.shape[-1] == 1 and x.shape[2] > 1 and x.shape[3] > 1:
            # If it's (B, S, H, W, 1) but S>1, take first view by default
            x = x[:, 0]
        else:
            raise ValueError(f"Unsupported 5D tensor shape for depth: {tuple(x.shape)}")

    # (B, H, W) -> (B, 1, H, W)
    if x.dim() == 3:
        return x.unsqueeze(1)

    # (B, 1, H, W) or (B, H, W, 1)
    if x.dim() == 4:
        if x.shape[1] == 1:
            return x
        if x.shape[-1] == 1:
            return x.permute(0, 3, 1, 2).contiguous()
        raise ValueError(f"Unsupported 4D tensor shape for depth (expect channel-first or channel-last singleton): {tuple(x.shape)}")

    raise ValueError(f"Expected tensor with dim 3/4/5, got shape={tuple(x.shape)}")


def _default_depth_mask(depth: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    """
    Default valid mask for depth:
    - finite
    - strictly greater than eps (eps=0 keeps common convention: 0 means invalid)
    Returns boolean mask with same shape as depth.
    """
    depth = _as_4d(depth)
    mask = torch.isfinite(depth)
    if eps is not None:
        mask = mask & (depth > float(eps))
    return mask


def _masked_mean_var(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6):
    """Compute per-sample masked mean/var over spatial dims, returns (mean, var) with shape (B, 1, 1, 1)."""
    x = _as_4d(x)
    mask = _as_4d(mask).to(dtype=x.dtype)
    # avoid division by zero
    count = mask.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
    mean = (x * mask).sum(dim=(2, 3), keepdim=True) / count
    var = (((x - mean) ** 2) * mask).sum(dim=(2, 3), keepdim=True) / count
    # numeric floor
    var = var.clamp_min(eps)
    return mean, var


def _normalize_depth_pair(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    mode: str = "minmax",
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Normalize depth maps to a comparable scale for SSIM/gradient losses.
    Uses target statistics (masked) and applies the same transform to pred.
    """
    pred = _as_4d(pred)
    target = _as_4d(target)
    mask = _as_4d(mask)

    mode = (mode or "minmax").lower()
    if mode == "none":
        return pred, target

    if mode == "minmax":
        # Per-sample min/max on valid pixels.
        # If a sample has no valid pixels, fallback to identity for that sample.
        # Compute min/max by masking invalid to +/-inf.
        tgt = target.clone()
        tgt_valid = mask.bool()
        # replace invalid with +inf for min, -inf for max
        t_min = tgt.masked_fill(~tgt_valid, float("inf")).amin(dim=(2, 3), keepdim=True)
        t_max = tgt.masked_fill(~tgt_valid, float("-inf")).amax(dim=(2, 3), keepdim=True)
        # Handle no-valid case: inf/-inf -> fallback
        bad = ~torch.isfinite(t_min) | ~torch.isfinite(t_max) | ((t_max - t_min).abs() < eps)
        t_min = torch.where(bad, torch.zeros_like(t_min), t_min)
        t_max = torch.where(bad, torch.ones_like(t_max), t_max)
        denom = (t_max - t_min).clamp_min(eps)
        pred_n = (pred - t_min) / denom
        tgt_n = (target - t_min) / denom
        pred_n = pred_n.clamp(0.0, 1.0)
        tgt_n = tgt_n.clamp(0.0, 1.0)
        return pred_n, tgt_n

    if mode == "zscore":
        mean, var = _masked_mean_var(target, mask, eps=eps)
        std = torch.sqrt(var + eps)
        return (pred - mean) / std, (target - mean) / std

    raise ValueError(f"Unknown depth normalization mode: {mode}")

def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    x = _as_4d(x)
    mask = _as_4d(mask).to(dtype=x.dtype)
    denom = mask.sum().clamp_min(1.0)
    return (x * mask).sum() / denom


def _masked_mean_per_sample(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Compute masked mean over spatial dims per sample.
    Returns shape (B, 1, 1, 1).
    """
    x = _as_4d(x)
    mask = _as_4d(mask).to(dtype=x.dtype)
    denom = mask.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
    out = (x * mask).sum(dim=(2, 3), keepdim=True) / denom
    return out.clamp_min(eps)

def metric_depth_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    mode: str = "logl1",
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Scale-sensitive depth loss to recover metric depth (meters).
    - mode='l1':    mean(|pred-target|) over valid pixels
    - mode='logl1': mean(|log(pred+eps)-log(target+eps)|) over valid pixels (recommended)
    """
    pred = _as_4d(pred)
    target = _as_4d(target)
    mask = _as_4d(mask)
    mode = (mode or "logl1").lower()

    if mode == "l1":
        return _masked_mean(torch.abs(pred - target), mask)

    if mode == "logl1":
        pred_p = pred.clamp_min(eps)
        tgt_p = target.clamp_min(eps)
        return _masked_mean(torch.abs(torch.log(pred_p) - torch.log(tgt_p)), mask)

    raise ValueError(f"Unknown metric depth loss mode: {mode}")


class SSIMLoss(nn.Module):
    """
    Structural Similarity Index (SSIM) Loss.
    Standard metric for perceptual image quality.
    """
    def __init__(self, kernel_size=3, reduction='mean'):
        super().__init__()
        self.kernel_size = kernel_size
        self.reduction = reduction
        self.pool = nn.AvgPool2d(kernel_size, stride=1, padding=kernel_size // 2)

    def forward(self, x, y, mask: torch.Tensor | None = None):
        # x, y: (B, 1, H, W)
        x = _as_4d(x)
        y = _as_4d(y)
        if mask is None:
            mask = torch.ones_like(x, dtype=torch.bool)
        mask = _as_4d(mask)

        # Means
        mu_x = self.pool(x)
        mu_y = self.pool(y)

        # Variances and Covariance
        sigma_x = self.pool(x ** 2) - mu_x ** 2
        sigma_y = self.pool(y ** 2) - mu_y ** 2
        sigma_xy = self.pool(x * y) - mu_x * mu_y

        # Constants
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        ssim_n = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
        ssim_d = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2)

        ssim = ssim_n / (ssim_d + 1e-8)

        loss = torch.clamp((1 - ssim) / 2, 0, 1)

        if self.reduction == 'mean':
            m = mask.to(dtype=loss.dtype)
            denom = m.sum().clamp_min(1.0)
            return (loss * m).sum() / denom
        return loss

class GradientLoss(nn.Module):
    """
    Edge-aware gradient loss.
    """
    def __init__(self):
        super().__init__()

    def gradient_x(self, img):
        return img[:, :, :, :-1] - img[:, :, :, 1:]

    def gradient_y(self, img):
        return img[:, :, :-1, :] - img[:, :, 1:, :]

    def forward(self, pred, target, mask: torch.Tensor | None = None):
        pred = _as_4d(pred)
        target = _as_4d(target)
        if pred.shape[-2:] != target.shape[-2:]:
            pred = F.interpolate(pred, size=target.shape[-2:], mode='bilinear', align_corners=False)
            if mask is not None:
                mask = F.interpolate(_as_4d(mask).float(), size=target.shape[-2:], mode="nearest").bool()
        if mask is None:
            mask = torch.ones_like(target, dtype=torch.bool)
        mask = _as_4d(mask)

        pred_dx = self.gradient_x(pred)
        pred_dy = self.gradient_y(pred)
        target_dx = self.gradient_x(target)
        target_dy = self.gradient_y(target)

        # valid masks for gradient pairs (both pixels must be valid)
        m_dx = mask[:, :, :, :-1] & mask[:, :, :, 1:]
        m_dy = mask[:, :, :-1, :] & mask[:, :, 1:, :]
        m_dx_f = m_dx.to(dtype=pred_dx.dtype)
        m_dy_f = m_dy.to(dtype=pred_dy.dtype)

        dx = torch.abs(pred_dx - target_dx) * m_dx_f
        dy = torch.abs(pred_dy - target_dy) * m_dy_f
        dx_den = m_dx_f.sum().clamp_min(1.0)
        dy_den = m_dy_f.sum().clamp_min(1.0)
        return dx.sum() / dx_den + dy.sum() / dy_den


class MultiScaleGradientLoss(nn.Module):
    """
    Multi-scale gradient loss (DA3-style).

    We compute GradientLoss at multiple downsample scales and average (or weighted-sum) them.
    """

    def __init__(self, scales: list[int] | tuple[int, ...] = (1, 2, 4)) -> None:
        super().__init__()
        self.scales = [int(s) for s in scales if int(s) >= 1]
        if not self.scales:
            self.scales = [1]
        self.base = GradientLoss()

    @staticmethod
    def _downsample_mask(mask: torch.Tensor, factor: int) -> torch.Tensor:
        """
        Downsample boolean mask by requiring *all* pixels in the pooling window to be valid.
        """
        mask = _as_4d(mask).float()
        if factor == 1:
            return mask.bool()
        # avg==1 means all valid in the window
        m = F.avg_pool2d(mask, kernel_size=factor, stride=factor)
        return (m >= 0.999).bool()

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        pred = _as_4d(pred)
        target = _as_4d(target)
        if mask is None:
            mask = _default_depth_mask(target)
        mask = _as_4d(mask)

        losses = []
        for s in self.scales:
            if s == 1:
                p_s, t_s, m_s = pred, target, mask
            else:
                p_s = F.avg_pool2d(pred, kernel_size=s, stride=s)
                t_s = F.avg_pool2d(target, kernel_size=s, stride=s)
                m_s = self._downsample_mask(mask, s)
            losses.append(self.base(p_s, t_s, mask=m_s))
        return torch.stack(losses).mean()


class DA3DepthLoss(nn.Module):
    """
    Depth-Anything-3 style depth loss with optional confidence term.

    Paper form (as provided by user):
      L_D = mean_{valid p} ( | D_c,p * D_hat_p - D_p | - lambda_c * log(D_c,p) )

    Notes:
    - For numerical stability, we clamp D_c to (eps, 1-eps) by default if it is intended as confidence in (0,1].
    - If you use D_c as a positive scale factor (>0), set `conf_domain="positive"` and we will clamp to eps only.
    """

    def __init__(self, lambda_c: float = 1.0, *, conf_domain: str = "unit", eps: float = 1e-6) -> None:
        super().__init__()
        self.lambda_c = float(lambda_c)
        self.conf_domain = str(conf_domain or "unit")
        self.eps = float(eps)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        conf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pred = _as_4d(pred)
        target = _as_4d(target)
        if mask is None:
            mask = _default_depth_mask(target)
        mask = _as_4d(mask).to(dtype=pred.dtype)

        if conf is None:
            conf = torch.ones_like(pred)
        conf = _as_4d(conf).to(dtype=pred.dtype)

        if self.conf_domain.lower() in ("unit", "(0,1)", "(0,1]"):
            conf = conf.clamp(min=self.eps, max=1.0 - self.eps)
        else:
            conf = conf.clamp_min(self.eps)

        # main term
        per = torch.abs(conf * pred - target)
        # regularization term (as written in user's excerpt)
        per = per - self.lambda_c * torch.log(conf)

        return _masked_mean(per, mask)

class AffineInvariantLoss(nn.Module):
    """
    Affine Invariant Loss (Scale and Shift Invariant).
    Commonly used in Depth Anything and MiDaS.
    """
    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred, target, mask=None):
        pred = _as_4d(pred)
        target = _as_4d(target)
        if mask is None:
            mask = _default_depth_mask(target)
        mask = _as_4d(mask).to(dtype=pred.dtype)

        # Ensure batch and channel dimensions match
        B_pred, C_pred = pred.shape[:2]
        B_target, C_target = target.shape[:2]

        if B_pred != B_target:
            raise ValueError(f"Batch size mismatch: pred has {B_pred}, target has {B_target}")

        # Resize pred to match target spatial dimensions
        if pred.shape[-2:] != target.shape[-2:]:
            pred = F.interpolate(pred, size=target.shape[-2:], mode='bilinear', align_corners=False)

        # Ensure channel dimensions match (should be 1 for depth)
        if C_pred != C_target:
            if C_pred == 1 and C_target > 1:
                # Take first channel of target
                target = target[:, 0:1, :, :]
            elif C_pred > 1 and C_target == 1:
                # Take first channel of pred
                pred = pred[:, 0:1, :, :]
            else:
                raise ValueError(f"Channel mismatch: pred has {C_pred}, target has {C_target}")

        # masked mean/var per sample
        pred_mean, pred_var = _masked_mean_var(pred, mask, eps=1e-6)
        tgt_mean, tgt_var = _masked_mean_var(target, mask, eps=1e-6)
        pred_norm = (pred - pred_mean) / torch.sqrt(pred_var + 1e-6)
        tgt_norm = (target - tgt_mean) / torch.sqrt(tgt_var + 1e-6)

        diff = torch.abs(pred_norm - tgt_norm) * mask
        denom = mask.sum(dim=(1, 2, 3)).clamp_min(1.0)  # per-sample
        loss_per = diff.sum(dim=(1, 2, 3)) / denom
        return loss_per.mean() if self.reduction == "mean" else loss_per

class CombinedDepthLoss(nn.Module):
    def __init__(
        self,
        alpha_grad: float = 0.5,
        alpha_ssim: float = 0.5,
        *,
        main_loss: str = "affine",
        grad_scales: list[int] | tuple[int, ...] = (1, 2, 4),
        metric_mode: str = "logl1",
        metric_eps: float = 1e-6,
    ):
        super().__init__()
        self.affine_loss = AffineInvariantLoss()
        self.grad_loss = MultiScaleGradientLoss(scales=grad_scales)
        self.ssim_loss = SSIMLoss()
        self.da3_loss = DA3DepthLoss()

        self.main_loss = str(main_loss or "affine").lower()
        self.alpha_grad = alpha_grad
        self.alpha_ssim = alpha_ssim
        self.metric_mode = metric_mode
        self.metric_eps = float(metric_eps)

    def forward(
        self,
        pred,
        target,
        mask=None,
        *,
        conf: torch.Tensor | None = None,
        normalize: bool = True,
        normalize_mode: str = "minmax",
        return_parts: bool = False,
    ):
        """
        pred: (B, 1, H, W)
        target: (B, 1, H, W)
        """
        pred = _as_4d(pred)
        target = _as_4d(target)
        if mask is None:
            mask = _default_depth_mask(target)
        mask = _as_4d(mask)

        # 1. Main Loss
        if self.main_loss in ("metric", "metric_depth", "metric_l1", "metric_logl1"):
            # Main supervision directly in metric depth space (meters).
            # This makes absolute scale identifiable without relying on affine-invariant loss.
            l_main = metric_depth_loss(
                pred=pred,
                target=target,
                mask=mask,
                mode=self.metric_mode,
                eps=self.metric_eps,
            )
        elif self.main_loss in ("da3", "da3_ld", "da3_depth"):
            l_main = self.da3_loss(pred, target, mask=mask, conf=conf)
        else:
            l_main = self.affine_loss(pred, target, mask)

        # Normalize for SSIM/Gradient to avoid depth-scale dominating these image-like losses
        if normalize:
            pred_n, tgt_n = _normalize_depth_pair(pred, target, mask, mode=normalize_mode)
        else:
            pred_n, tgt_n = pred, target

        # 2. Gradient Loss (masked)
        l_grad = self.grad_loss(pred_n, tgt_n, mask=mask)

        # 3. SSIM Loss (masked)
        l_ssim = self.ssim_loss(pred_n, tgt_n, mask=mask)
        total = l_main + self.alpha_grad * l_grad + self.alpha_ssim * l_ssim

        if not return_parts:
            return total

        # Return an explicit breakdown for logging/debugging.
        # - *_raw: unweighted component value
        # - *_w:   weighted contribution to total loss
        return {
            "total": total,
            "main_raw": l_main,
            "grad_raw": l_grad,
            "ssim_raw": l_ssim,
            "main_w": l_main,
            "grad_w": self.alpha_grad * l_grad,
            "ssim_w": self.alpha_ssim * l_ssim,
            "alpha_grad": float(self.alpha_grad),
            "alpha_ssim": float(self.alpha_ssim),
            "main_loss": str(self.main_loss),
            "normalize": bool(normalize),
            "normalize_mode": str(normalize_mode),
        }
