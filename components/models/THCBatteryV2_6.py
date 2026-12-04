"""V2.6 寿命回归，直接接收 BatteryLifeXQDateset 的六通道容量曲线。"""

from copy import deepcopy

import torch
from torch import nn

from core.register.registryhub import R


class HalfCycleEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        charge = nn.Sequential(
            nn.Conv1d(6, 16, 7, stride=2, padding=3, padding_mode="reflect"),
            nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv1d(16, 32, 5, stride=2, padding=2, padding_mode="reflect"),
            nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv1d(32, 48, 3, stride=2, padding=1, padding_mode="reflect"),
            nn.GroupNorm(6, 48), nn.GELU(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(1), nn.Linear(48 * 4, 32),
        )
        self.curves = nn.ModuleDict({"charge": charge, "discharge": deepcopy(charge)})

    def forward(self, curves):
        charge = self.curves["charge"](curves[:, 0])
        discharge = self.curves["discharge"](curves[:, 1])
        return torch.cat((charge, discharge), dim=-1)


@R.model.register("THCBatteryV2.6")
class Model(nn.Module):
    """充放电 CNN、两层圈间 Transformer、CLS 线性寿命回归。"""

    def __init__(self, datafactory):
        super().__init__()
        if getattr(datafactory, "channels", None) != ("V", "I", "Q", "rV", "rI", "rQ"):
            raise ValueError("THCBatteryV2.6 requires six capacity-aligned channels from BatteryLifeXQDateset")
        self.cycles = datafactory.early_cycle_threshold
        self.half_encoder = HalfCycleEncoder()
        self.cls = nn.Parameter(torch.randn(1, 1, 64) * .02)
        self.position = nn.Parameter(torch.randn(1, self.cycles + 1, 64) * .02)
        self.temporal = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(64, 4, 128, dropout=.1, activation="gelu",
                                       batch_first=True, norm_first=True),
            num_layers=2, enable_nested_tensor=False,
        )
        self.life_head = nn.Linear(64, 1)

    def forward(self, cycle_curve_data, curve_attn_mask, return_embedding=False):
        if cycle_curve_data.ndim != 5 or cycle_curve_data.shape[1:] != (self.cycles, 2, 6, 128):
            raise ValueError(f"Expected [B,{self.cycles},2,6,128], got {tuple(cycle_curve_data.shape)}")
        if curve_attn_mask.shape != cycle_curve_data.shape[:2]:
            raise ValueError("curve_attn_mask must have shape [B,T]")
        visible = curve_attn_mask.bool()
        batch = cycle_curve_data.size(0)
        cycles = self.half_encoder(cycle_curve_data.flatten(0, 1)).reshape(batch, self.cycles, 64)
        tokens = torch.cat((self.cls.expand(batch, -1, -1), cycles), dim=1) + self.position
        padding = torch.cat((torch.zeros_like(visible[:, :1]), ~visible), dim=1)
        cls = self.temporal(tokens, src_key_padding_mask=padding)[:, 0]
        prediction = self.life_head(cls)
        return (prediction, cls) if return_embedding else prediction
