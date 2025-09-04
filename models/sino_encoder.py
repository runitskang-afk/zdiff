import torch
import torch.nn as nn

class SinoEncoder(nn.Module):
    # Simple 2D CNN encoder for sinograms. Output a conditioning vector c.
    def __init__(self, out_dim=128, in_ch=1):
        super().__init__()
        ch = 32
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, ch, 3, 2, 1), nn.GELU(),
            nn.Conv2d(ch, ch, 3, 2, 1), nn.GELU(),
            nn.Conv2d(ch, ch*2, 3, 2, 1), nn.GELU(),
            nn.Conv2d(ch*2, ch*2, 3, 2, 1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(ch*2, out_dim)
    def forward(self, sino, geom_tokens=None):
        # sino: [B,1,H,W]
        x = self.conv(sino).flatten(1)
        c = self.fc(x)
        if geom_tokens is not None and geom_tokens.numel() > 0:
            c = torch.cat([c, geom_tokens], dim=-1)
        return c
