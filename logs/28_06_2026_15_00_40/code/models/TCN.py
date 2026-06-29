import torch
import torch.nn as nn

class TemporalBlock(nn.Module):
    """Depthwise temporal Conv3d (k_t,1,1) with dilation, then pointwise mix."""
    def __init__(self, C, k_t=3, k_h=1, k_w =1, dilation=1, causal=True):
        super().__init__()
        assert k_t % 2 == 1, "Use an odd k_t (e.g., 3,5,7) for clean 'same' padding."
        assert k_t % 2 == 1, "Use odd k_t (e.g., 3,5,7)."
        assert k_h % 2 == 1 and k_w % 2 == 1, "Use odd k_h/k_w for same padding."
        
        pad_t = (k_t-1)*dilation if causal else (k_t//2)*dilation
        pad_h = k_h // 2
        pad_w = k_w // 2

        self.causal = causal
        self.pad_t = pad_t
        self.dw = nn.Conv3d(C, C, kernel_size=(k_t,k_h,k_w),
                            dilation=(dilation,1,1),
                            padding=(pad_t, pad_h, pad_w), groups=C, bias=False)
        self.pw = nn.Conv3d(C, C, kernel_size=1, bias=False)
        self.gn = nn.GroupNorm(min(32,C), C)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):  # x: [B, C, T, H, W]
        y = x
        y = self.dw(y) 
        if self.causal:
            # trim future leakage from right padding to keep causality
            y = y[:, :, :x.size(2), :, :]
        y = self.pw(y)
        y = self.act(self.gn(y))
        return x + y

class TemporalTCN(nn.Module):
    """Stack of dilated temporal blocks: receptive field grows like a TCN."""
    def __init__(self, C, blocks=3, k_t=3, k_h=1, k_w=1, causal=True):
        super().__init__()
        self.blocks = nn.Sequential(*[
            TemporalBlock(C, k_t=k_t, k_h=k_h, k_w=k_w, dilation=2**i, causal=causal)
            for i in range(blocks)
        ])
    def forward(self, x):  # [B, C, T, H, W]
        return self.blocks(x)
