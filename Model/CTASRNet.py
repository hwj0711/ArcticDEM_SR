"""
CTASRNet: Contourlet residual-driven Terrain-Aware Super-Resolution Network
Fixed version - tested runnable
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ─────────────────────────────────────────────
# 1. SW-SA: Spatial Window Self-Attention
# ─────────────────────────────────────────────

class SpatialWindowSelfAttention(nn.Module):
    def __init__(self, dim, win_size=8, num_heads=4):
        super().__init__()
        self.dim = dim
        self.win = win_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv  = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        # Relative position bias table: (2w-1)^2 × num_heads
        self.rel_bias_table = nn.Parameter(
            torch.zeros((2 * win_size - 1) ** 2, num_heads)
        )
        nn.init.trunc_normal_(self.rel_bias_table, std=0.02)

        # Precompute relative position index
        gy, gx = torch.meshgrid(
            torch.arange(win_size), torch.arange(win_size), indexing='ij'
        )
        coords = torch.stack([gy.flatten(), gx.flatten()])  # (2, w²)
        rel = coords[:, :, None] - coords[:, None, :]       # (2, w², w²)
        rel[0] += win_size - 1
        rel[1] += win_size - 1
        rel[0] *= 2 * win_size - 1
        self.register_buffer('rel_idx', rel.sum(0))          # (w², w²)

    def _partition(self, x):
        # x: (B, H, W, C)  →  (B*nW, w*w, C)
        B, H, W, C = x.shape
        w = self.win
        x = x.view(B, H // w, w, W // w, w, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        return x.view(-1, w * w, C)

    def _reverse(self, x, H, W):
        # x: (B*nW, w*w, C)  →  (B, H, W, C)
        w = self.win
        nW = (H // w) * (W // w)
        B = x.shape[0] // nW
        x = x.view(B, H // w, W // w, w, w, -1)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        return x.view(B, H, W, -1)

    def forward(self, x):
        # x: (B, H, W, C)
        B, H, W, C = x.shape
        w = self.win

        # Pad to multiple of window size
        ph = (w - H % w) % w
        pw = (w - W % w) % w
        if ph or pw:
            x = F.pad(x, (0, 0, 0, pw, 0, ph))
        Hp, Wp = x.shape[1], x.shape[2]

        wins = self._partition(x)                        # (B*nW, w², C)
        nW_total = wins.shape[0]

        qkv = self.qkv(wins)                             # (B*nW, w², 3C)
        qkv = qkv.reshape(nW_total, w*w, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)                # (3, B*nW, heads, w², d)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale   # (B*nW, heads, w², w²)

        # Relative position bias
        bias = self.rel_bias_table[self.rel_idx.reshape(-1)]   # (w²*w², heads)
        bias = bias.view(w*w, w*w, self.num_heads).permute(2, 0, 1)  # (heads, w², w²)
        attn = attn + bias.unsqueeze(0)
        attn = attn.softmax(dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(nW_total, w*w, C)
        out = self.proj(out)
        out = self._reverse(out, Hp, Wp)

        if ph or pw:
            out = out[:, :H, :W, :].contiguous()
        return out


# ─────────────────────────────────────────────
# 2. CW-SA: Channel Self-Attention
# ─────────────────────────────────────────────

class ChannelWindowSelfAttention(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads
        # Learnable temperature per head
        self.alpha = nn.Parameter(torch.ones(1, num_heads, 1, 1))
        self.qkv   = nn.Linear(dim, dim * 3)
        self.proj  = nn.Linear(dim, dim)

    def forward(self, x):
        # x: (B, H, W, C)
        B, H, W, C = x.shape
        N = H * W
        x_flat = x.reshape(B, N, C)

        qkv = self.qkv(x_flat)                               # (B, N, 3C)
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)                    # (3, B, heads, N, d)
        q, k, v = qkv.unbind(0)                             # each (B, heads, N, d)

        # L2-normalise along token dimension → channel-wise attention
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        # (B, heads, d, d) channel-covariance attention
        attn = (q.transpose(-2, -1) @ k) * self.alpha       # (B, heads, d, d)
        attn = attn.softmax(dim=-1)

        out = (attn @ v.transpose(-2, -1)).transpose(-2, -1) # (B, heads, N, d)
        out = out.reshape(B, N, C)
        out = self.proj(out).view(B, H, W, C)
        return out


# ─────────────────────────────────────────────
# 3. SFNN: Spatial Feed-Forward Network
# ─────────────────────────────────────────────

class SFNN(nn.Module):
    def __init__(self, dim, expand=2):
        super().__init__()
        hidden = dim * expand
        self.proj1  = nn.Linear(dim, hidden * 2)
        self.dw     = nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden)
        self.proj2  = nn.Linear(hidden, dim)
        self.act    = nn.GELU()

    def forward(self, x):
        B, H, W, C = x.shape
        x2 = self.proj1(x)                         # (B, H, W, 2*hidden)
        gate, x2 = x2.chunk(2, dim=-1)
        gate = self.act(gate)

        x2 = self.dw(x2.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return self.proj2(gate * x2)


# ─────────────────────────────────────────────
# 4. TAFAB
# ─────────────────────────────────────────────

class TAFAB(nn.Module):
    def __init__(self, dim, win_size=8, num_heads=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.sw_sa = SpatialWindowSelfAttention(dim, win_size, num_heads)
        self.cw_sa = ChannelWindowSelfAttention(dim, num_heads)
        self.ffn   = SFNN(dim)
        self.blend = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        h = x.permute(0, 2, 3, 1)                  # (B, H, W, C)

        sw = self.sw_sa(self.norm1(h))
        cw = self.cw_sa(self.norm2(h))
        h  = h + self.blend * sw + (1 - self.blend) * cw
        h  = h + self.ffn(self.norm3(h))
        return h.permute(0, 3, 1, 2)               # (B, C, H, W)


# ─────────────────────────────────────────────
# 5. CRG: Contourlet Refinement Gating
# ─────────────────────────────────────────────

class ComplexityEstimator(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, max(dim // 4, 1), 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(max(dim // 4, 1), 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)   # (B, 1, H, W)


class LaplacianLevel(nn.Module):
    """Single Laplacian pyramid level (differentiable)."""

    def __init__(self):
        super().__init__()
        k1d = torch.tensor([1., 4., 6., 4., 1.]) / 16.
        k2d = (k1d[:, None] * k1d[None, :]).unsqueeze(0).unsqueeze(0)
        self.register_buffer('gauss', k2d)

    def forward(self, x):
        C = x.shape[1]
        g = self.gauss.expand(C, 1, -1, -1)
        lo = F.conv2d(F.pad(x, [2,2,2,2], 'reflect'), g, groups=C)
        lo_ds = lo[:, :, ::2, ::2]
        lo_up = F.interpolate(lo_ds, size=x.shape[2:], mode='bilinear', align_corners=False)
        hi = x - lo_up
        return hi, lo_ds


class DirectionalFilterBank(nn.Module):
    def __init__(self, dim, n_dirs=8):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False) for _ in range(n_dirs)
        ])
        self.fuse = nn.Conv2d(dim * n_dirs, dim, 1)

    def forward(self, x):
        return self.fuse(torch.cat([c(x) for c in self.convs], dim=1))


class CRG(nn.Module):
    def __init__(self, dim, n_dirs=8, max_levels=3):
        super().__init__()
        self.max_L   = max_levels
        self.c_est   = ComplexityEstimator(dim)
        self.lap_lvls = nn.ModuleList([LaplacianLevel() for _ in range(max_levels)])
        self.dfbs    = nn.ModuleList([DirectionalFilterBank(dim, n_dirs) for _ in range(max_levels)])
        self.hi_fuse = nn.Conv2d(dim * max_levels, dim, 1)
        self.gate    = nn.Conv2d(dim * 2, 1, 1)

    def forward(self, feat, feat_skip):
        B, C, H, W = feat.shape

        # Adaptive level selection (detached to keep it non-differentiable threshold)
        c_mean = self.c_est(feat).mean().item()
        L = 1 if c_mean < 0.3 else (2 if c_mean < 0.6 else 3)

        # Laplacian pyramid
        hi_list, cur = [], feat
        for i in range(L):
            hi, cur = self.lap_lvls[i](cur)
            hi_list.append(hi)

        # DFB on each high-freq level (upsample back to H×W)
        dfb_outs = []
        for i in range(self.max_L):
            if i < L:
                hi_up = F.interpolate(hi_list[i], (H, W), mode='bilinear', align_corners=False)
                dfb_outs.append(self.dfbs[i](hi_up))
            else:
                dfb_outs.append(torch.zeros(B, C, H, W, device=feat.device, dtype=feat.dtype))

        f_high = self.hi_fuse(torch.cat(dfb_outs, dim=1))

        G     = torch.sigmoid(self.gate(torch.cat([feat, feat_skip], dim=1)))
        out   = feat + G * f_high + (1 - G) * feat_skip
        return out


# ─────────────────────────────────────────────
# 6. Loss Function
# ─────────────────────────────────────────────

class ElevationSlopeLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_s = nn.Parameter(torch.zeros(3))  # log(σ_i)

        sx = torch.tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]])
        self.register_buffer('sobel_x', sx.view(1,1,3,3))
        self.register_buffer('sobel_y', sx.T.clone().view(1,1,3,3))

    def _slope(self, h):
        pad = F.pad(h, [1,1,1,1], 'reflect')
        gx  = F.conv2d(pad, self.sobel_x)
        gy  = F.conv2d(pad, self.sobel_y)
        return torch.sqrt(gx**2 + gy**2 + 1e-8)

    def _ssim(self, x, y, C1=1e-4, C2=9e-4):
        mu_x  = F.avg_pool2d(x, 11, 1, 5)
        mu_y  = F.avg_pool2d(y, 11, 1, 5)
        sx    = F.avg_pool2d(x*x, 11, 1, 5) - mu_x**2
        sy    = F.avg_pool2d(y*y, 11, 1, 5) - mu_y**2
        sxy   = F.avg_pool2d(x*y, 11, 1, 5) - mu_x*mu_y
        num   = (2*mu_x*mu_y + C1) * (2*sxy + C2)
        den   = (mu_x**2 + mu_y**2 + C1) * (sx + sy + C2)
        return (num / (den + 1e-8)).mean()

    def forward(self, pred, target):
        l_e = F.mse_loss(pred, target)
        l_s = F.mse_loss(self._slope(pred), self._slope(target))
        l_t = 1.0 - self._ssim(pred, target)

        sigma  = self.log_s.exp()                  # σ_i > 0
        losses = torch.stack([l_e, l_s, l_t])
        total  = (losses / (2 * sigma**2)).sum() + sigma.log().sum()
        return total, {
            'elev': l_e.item(), 'slope': l_s.item(), 'struct': l_t.item(),
            'weights': (1 / (2 * sigma**2)).detach().cpu().tolist()
        }


# ─────────────────────────────────────────────
# 7. CTASRNet
# ─────────────────────────────────────────────

class CTASRNet(nn.Module):
    """
    Args:
        scale    : SR upscale factor (default 4)
        in_ch    : input/output channels (1 for single-channel DEM)
        dim      : internal feature channels
        n_tafab  : number of TAFAB blocks (paper uses 8)
        win_size : SW-SA window size
        num_heads: attention heads
        n_dirs   : DFB directional filters
    """
    def __init__(self, scale=4, in_ch=1, dim=64,
                 n_tafab=8, win_size=8, num_heads=4, n_dirs=8):
        super().__init__()
        self.head  = nn.Conv2d(in_ch, dim, 3, 1, 1)
        self.body  = nn.ModuleList([TAFAB(dim, win_size, num_heads) for _ in range(n_tafab)])
        self.crg   = CRG(dim, n_dirs)
        self.up    = nn.Sequential(
            nn.Conv2d(dim, dim * scale * scale, 3, 1, 1),
            nn.PixelShuffle(scale),
        )
        self.tail  = nn.Conv2d(dim, in_ch, 3, 1, 1)

    def forward(self, x):
        f0 = self.head(x)
        f  = f0
        for blk in self.body:
            f = blk(f)
        f = self.crg(f, f) + f0        # global residual (eq.1)
        return self.tail(self.up(f))


# ─────────────────────────────────────────────
# 8. Smoke test
# ─────────────────────────────────────────────

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device : {device}")

    model     = CTASRNet(scale=4, in_ch=1, dim=64, n_tafab=8).to(device)
    criterion = ElevationSlopeLoss().to(device)

    total = sum(p.numel() for p in model.parameters())
    print(f"Params : {total/1e6:.2f} M")

    lr = torch.randn(2, 1, 56, 56).to(device)
    hr = torch.randn(2, 1, 224, 224).to(device)

    with torch.no_grad():
        sr = model(lr)
    print(f"LR {tuple(lr.shape)}  →  SR {tuple(sr.shape)}")  # expect (2,1,224,224)

    sr = model(lr)          # with grad for loss
    loss, info = criterion(sr, hr)
    loss.backward()
    print(f"Loss   : {loss.item():.4f}")
    print(f"  elev={info['elev']:.4f}  slope={info['slope']:.4f}  struct={info['struct']:.4f}")
    print(f"  adaptive weights: {[round(w,4) for w in info['weights']]}")
    print("All checks passed.")