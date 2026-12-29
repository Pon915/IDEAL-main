"""Unsupervised intensity and gradient losses for luminance fusion."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Sobelxy(nn.Module):
    """Compute absolute horizontal and vertical Sobel responses."""

    def __init__(self, device=None):
        super().__init__()
        kernel = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]],
                              dtype=torch.float32, device=device)
        self.register_buffer("weightx", kernel[None, None])
        self.register_buffer("weighty", kernel.T.contiguous()[None, None])

    def forward(self, image):
        dx = F.conv2d(image, self.weightx, padding=1)
        dy = F.conv2d(image, self.weighty, padding=1)
        return dx.abs(), dy.abs()


def FusionLoss(vi, ir, fu, weights=(10.0, 10.0), device=None, *, sobel=None):
    """Return total, intensity and gradient loss for three [B, 1, H, W] images.

    The weights apply to intensity and gradient loss, respectively.
    """
    if sobel is None:
        sobel = Sobelxy(device if device is not None else vi.device)
    vx, vy = sobel(vi)
    ix, iy = sobel(ir)
    fx, fy = sobel(fu)
    gradient = F.l1_loss(torch.max(vx, ix), fx) + F.l1_loss(torch.max(vy, iy), fy)
    intensity = torch.mean((fu - torch.max(vi, ir)).pow(2))
    total = weights[0] * intensity + weights[1] * gradient
    return total, intensity, gradient
