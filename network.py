"""IDEAL fusion network for registered visible and infrared images."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def RGB2YCrCb(rgb_image: torch.Tensor):
    R = rgb_image[:, 0:1]
    G = rgb_image[:, 1:2]
    B = rgb_image[:, 2:3]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cr = (R - Y) * 0.713 + 0.5
    Cb = (B - Y) * 0.564 + 0.5
    Y = Y.clamp(0.0, 1.0)
    Cr = Cr.clamp(0.0, 1.0).detach()
    Cb = Cb.clamp(0.0, 1.0).detach()
    return Y, Cb, Cr


def YCbCr2RGB(Y: torch.Tensor, Cb: torch.Tensor, Cr: torch.Tensor):
    ycrcb = torch.cat([Y, Cr, Cb], dim=1)  # [B,3,H,W]
    B, _, H, W = ycrcb.shape
    im_flat = ycrcb.permute(0, 2, 3, 1).reshape(-1, 3)

    mat = torch.tensor(
        [[1.0, 1.0, 1.0],
         [1.403, -0.714, 0.0],
         [0.0, -0.344, 1.773]],
        device=Y.device, dtype=Y.dtype
    )
    bias = torch.tensor([0.0, -0.5, -0.5], device=Y.device, dtype=Y.dtype)

    temp = (im_flat + bias).mm(mat)
    out = temp.reshape(B, H, W, 3).permute(0, 3, 1, 2)
    return out.clamp(0.0, 1.0)


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class PlainCNN4ScaleEncoder_8_16_24_32(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.s1 = nn.Sequential(
            ConvBNReLU(in_channels, 8, k=3, s=2, p=1),
            ConvBNReLU(8, 8, k=3, s=1, p=1),
        )
        self.s2 = nn.Sequential(
            ConvBNReLU(8, 16, k=3, s=2, p=1),
            ConvBNReLU(16, 16, k=3, s=1, p=1),
        )
        self.s3 = nn.Sequential(
            ConvBNReLU(16, 24, k=3, s=2, p=1),
            ConvBNReLU(24, 24, k=3, s=1, p=1),
        )
        self.s4 = nn.Sequential(
            ConvBNReLU(24, 32, k=3, s=2, p=1),
            ConvBNReLU(32, 32, k=3, s=1, p=1),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        f1 = self.s1(x)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        f4 = self.s4(f3)
        return f1, f2, f3, f4


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Decoder4Scale_8_16_24_32(nn.Module):
    def __init__(self):
        super().__init__()
        self.dec3 = ConvBlock(64 + 48, 48)
        self.dec2 = ConvBlock(48 + 32, 32)
        self.dec1 = ConvBlock(32 + 16, 16)
        self.conv_final1 = nn.Conv2d(16, 8, 3, padding=1)
        self.conv_final2 = nn.Conv2d(8, 1, 3, padding=1)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def _upsample(self, x):
        return F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)

    def forward(self, f1, f2, f3, f4):
        x = f4
        x = self._upsample(x)
        x = torch.cat([x, f3], dim=1)
        x = self.dec3(x)

        x = self._upsample(x)
        x = torch.cat([x, f2], dim=1)
        x = self.dec2(x)

        x = self._upsample(x)
        x = torch.cat([x, f1], dim=1)
        x = self.dec1(x)

        x = self._upsample(x)
        x = F.relu(self.conv_final1(x), inplace=True)
        out = self.conv_final2(x)
        return torch.tanh(out)


def _pick_gn_groups(C: int) -> int:
    for g in (8, 4, 2, 1):
        if C % g == 0:
            return g
    return 1


class DecisionAttentionSpatialLite(nn.Module):
    """Modal difference attention with dense queries and pooled keys and values."""

    def __init__(self, in_channel, n_head=1, kv_stride=4, query_chunk=4096):
        super().__init__()
        if in_channel % n_head != 0:
            raise ValueError("in_channel must be divisible by n_head")
        self.n_head = n_head
        self.head_dim = in_channel // n_head
        self.kv_stride = int(kv_stride)
        self.query_chunk = int(query_chunk)

        self.proj_in = nn.Conv2d(in_channel * 3, in_channel, 1, bias=False)
        self.norm = nn.GroupNorm(_pick_gn_groups(in_channel), in_channel)

        self.q = nn.Conv2d(in_channel, in_channel, 1, bias=False)
        self.k = nn.Conv2d(in_channel, in_channel, 1, bias=False)
        self.v = nn.Conv2d(in_channel, in_channel, 1, bias=False)
        self.out = nn.Conv2d(in_channel, in_channel, 1, bias=False)

        self.diff_proj = nn.Conv2d(in_channel, in_channel, 1, bias=False)
        self.map_conv = nn.Conv2d(in_channel * 2, 1, 1, bias=True)

    def _downsample(self, x):
        if self.kv_stride <= 1:
            return x
        return F.avg_pool2d(x, kernel_size=self.kv_stride, stride=self.kv_stride)

    def forward(self, feat_ir, feat_vi, feat_diff=None):
        if feat_ir.shape != feat_vi.shape:
            raise ValueError("feat_ir and feat_vi must have the same shape")
        batch, channels, height, width = feat_ir.shape

        if feat_diff is None:
            feat_diff = (feat_ir - feat_vi).abs()

        x = self.proj_in(torch.cat([feat_ir, feat_vi, feat_diff], dim=1))
        x = self.norm(x)
        pooled = self._downsample(x)

        def heads(tensor):
            return tensor.view(batch, self.n_head, self.head_dim, -1).transpose(-2, -1)

        query = heads(self.q(x))
        keys = heads(self.k(pooled)).transpose(-2, -1)
        values = heads(self.v(pooled))

        def attend(q):
            logits = (q @ keys) / math.sqrt(self.head_dim)
            return torch.softmax(logits, dim=-1) @ values

        # Each query still attends to every key. Bound memory at test time.
        if not self.training and 0 < self.query_chunk < query.size(2):
            context = torch.cat([attend(q) for q in query.split(self.query_chunk, dim=2)], dim=2)
        else:
            context = attend(query)
        context = context.transpose(-2, -1).contiguous().view(batch, channels, height, width)
        context = self.out(context) + x
        difference = self.diff_proj(feat_diff)
        attention = torch.sigmoid(self.map_conv(torch.cat([context, difference], dim=1)))
        return feat_ir, feat_vi, attention


class EvidentialGateFFT(nn.Module):
    """Estimate the infrared contribution and uncertainty from local spectra."""

    def __init__(
        self,
        patch_size: int = 8,
        stride: int = 4,
        gamma_entropy: float = 2.0,
        lambda_prior: float = 1.0,
        complement_strength: float = 1.0,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.patch_size = int(patch_size)
        self.stride = int(stride)
        self.gamma_entropy = float(gamma_entropy)
        self.lambda_prior = float(lambda_prior)
        self.complement_strength = float(complement_strength)
        self.eps = float(eps)
        self.unfold = nn.Unfold(kernel_size=self.patch_size, stride=self.stride)

    @staticmethod
    def _power_spectrum(patch_bcp2: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        X = torch.fft.fft2(patch_bcp2, norm="ortho")
        P = (X.real * X.real + X.imag * X.imag).clamp_min(eps)
        return P

    @staticmethod
    def _entropy_from_power(P_bcp2: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        B, C, P, _ = P_bcp2.shape
        p = P_bcp2.view(B, C, -1)
        p = p / (p.sum(dim=-1, keepdim=True) + eps)
        H = -(p * torch.log(p + eps)).sum(dim=-1)
        return H.mean(dim=1)

    def _patch_mean(self, map_b1hw: torch.Tensor, L_expected: int) -> torch.Tensor:
        P = self.patch_size
        patches = self.unfold(map_b1hw)  # [B, P*P, L]
        L = patches.shape[-1]
        if L != L_expected:
            raise ValueError(f"Patch count mismatch: got {L}, expected {L_expected}.")
        return patches.view(map_b1hw.size(0), P * P, L).mean(dim=1)  # [B,L]

    def forward(self, feat_ir: torch.Tensor, feat_vi: torch.Tensor, A: torch.Tensor = None):
        if feat_ir.shape != feat_vi.shape:
            raise ValueError("feat_ir and feat_vi must have the same shape")
        B, C, H, W = feat_ir.shape
        P = self.patch_size

        ir_cols = self.unfold(feat_ir)
        vi_cols = self.unfold(feat_vi)
        L = ir_cols.size(-1)

        ir_p = ir_cols.transpose(1, 2).contiguous().view(B * L, C, P, P)
        vi_p = vi_cols.transpose(1, 2).contiguous().view(B * L, C, P, P)

        P_ir = self._power_spectrum(ir_p, self.eps)
        P_vi = self._power_spectrum(vi_p, self.eps)

        E_ir = P_ir.mean(dim=1).mean(dim=(1, 2))
        E_vi = P_vi.mean(dim=1).mean(dim=(1, 2))

        C_ir = torch.relu(P_ir - P_vi).mean(dim=1).mean(dim=(1, 2))
        C_vi = torch.relu(P_vi - P_ir).mean(dim=1).mean(dim=(1, 2))

        H_ir = self._entropy_from_power(P_ir, self.eps)
        H_vi = self._entropy_from_power(P_vi, self.eps)

        r_ir = torch.exp(-self.gamma_entropy * H_ir)
        r_vi = torch.exp(-self.gamma_entropy * H_vi)

        d = 1.0
        if A is not None:
            if A.shape[-2:] != (H, W):
                A = F.interpolate(A, size=(H, W), mode="bilinear", align_corners=False)
            d = self._patch_mean(A.clamp(0, 1), L).reshape(-1)

        e_ir = d * r_ir * (E_ir + self.complement_strength * C_ir)
        e_vi = d * r_vi * (E_vi + self.complement_strength * C_vi)

        lam = self.lambda_prior
        w_ir = (e_ir + lam) / (e_ir + e_vi + 2.0 * lam + self.eps)
        u = (2.0 * lam) / (e_ir + e_vi + 2.0 * lam + self.eps)

        # Calibrate patch weights before folding (Eq. 32).
        w_ir = (1.0 - u) * w_ir + u * 0.5
        w_ir = w_ir.clamp(0.0, 1.0)

        # Average overlapping patches without padding, as in the released checkpoint.
        fold = nn.Fold(output_size=(H, W), kernel_size=P, stride=self.stride)
        ones = feat_ir.new_ones((B, P * P, L))
        coverage = fold(ones) + self.eps

        def backfill(values):
            tokens = values.view(B, 1, L).repeat(1, P * P, 1)
            return (fold(tokens) / coverage).clamp(0.0, 1.0)

        return backfill(w_ir), backfill(u)


class FusionNet(nn.Module):
    """Fuse RGB and infrared inputs into luminance and RGB outputs in [0, 1]."""

    def __init__(
        self,
        decision_layers=(1, 2, 3, 4),
        use_gate_layers=(1, 2, 3, 4),
        decattn_heads=1,
        gate_patch=8,
        gate_stride=4,
        gate_gamma=2.0,
        gate_lambda=1.0,
        gate_comp=1.0,
        gate_detach_A=False,
        query_chunk=4096,
    ):
        super().__init__()
        self.rgb_encoder = PlainCNN4ScaleEncoder_8_16_24_32(in_channels=3)
        self.thermal_encoder = PlainCNN4ScaleEncoder_8_16_24_32(in_channels=1)
        self.gate_detach_A = gate_detach_A
        channels = (8, 16, 24, 32)
        # Keep the original module names and initialization order for checkpoint loading.
        for level, (width, stride) in enumerate(zip(channels, (8, 4, 2, 1)), start=1):
            if level in decision_layers:
                layer = DecisionAttentionSpatialLite(width, decattn_heads, stride, query_chunk)
                self.add_module(f"decattn{level}", layer)
        for level in range(1, 5):
            if level in use_gate_layers:
                gate = EvidentialGateFFT(
                    patch_size=gate_patch,
                    stride=gate_stride,
                    gamma_entropy=gate_gamma,
                    lambda_prior=gate_lambda,
                    complement_strength=gate_comp,
                )
                self.add_module(f"gate{level}", gate)
        for level, width in enumerate(channels, start=1):
            self.add_module(f"fuse_in{level}", nn.InstanceNorm2d(2 * width, affine=True))
        self.decoder = Decoder4Scale_8_16_24_32()

    def _fuse_scale(self, level, vi, ir):
        mda = getattr(self, f"decattn{level}", None)
        gate = getattr(self, f"gate{level}", None)
        if gate is not None:
            attention = None
            if mda is not None:
                # The optional training setting reproduces the checkpoint's fixed MDA.
                track = torch.is_grad_enabled() and not (self.training and self.gate_detach_A)
                with torch.set_grad_enabled(track):
                    _, _, attention = mda(ir, vi)
            weight, uncertainty = gate(ir, vi, attention)
            # The second calibration acts on the spatial maps (Eq. 34).
            weight = (1.0 - uncertainty) * weight + uncertainty * 0.5
            vi = vi * (1.0 - weight)
            ir = ir * weight
        normalize = getattr(self, f"fuse_in{level}")
        return normalize(torch.cat([vi, ir], dim=1))

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor):
        """Expect aligned NCHW images with three visible channels and one IR channel."""
        if rgb.ndim != 4 or rgb.size(1) != 3 or depth.ndim != 4 or depth.size(1) < 1:
            raise ValueError("Expected (RGB, infrared) tensors in NCHW format.")
        if rgb.shape[0] != depth.shape[0] or rgb.shape[2:] != depth.shape[2:]:
            raise ValueError("RGB and infrared images must be aligned.")

        _, cb, cr = RGB2YCrCb(rgb)
        visible = self.rgb_encoder(rgb)
        infrared = self.thermal_encoder(depth[:, :1])
        features = [
            self._fuse_scale(level, vi, ir)
            for level, (vi, ir) in enumerate(zip(visible, infrared), start=1)
        ]
        y = ((self.decoder(*features) + 1.0) * 0.5).clamp(0.0, 1.0)
        return y, YCbCr2RGB(y, cb, cr)
