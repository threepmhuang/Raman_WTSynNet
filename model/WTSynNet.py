import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_, DropPath
from timm.models.registry import register_model
from model.wtConv1d import WTConv1d

class Block(nn.Module):
    def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6, mode="sum", wt_levels=1, wt_type='db2',drop=0.):
        super().__init__()
        self.mode = mode
        self.norm = nn.LayerNorm(dim)
        self.dwconv = WTConv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=7,
            stride=1,
            bias=True,
            wt_levels=wt_levels,
            wt_type=wt_type
        )
        self.f = nn.Conv1d(dim, 6 * dim, kernel_size=1)
        self.act = nn.GELU()
        self.g = nn.Conv1d(3 * dim, dim, kernel_size=1)
        self.dropout = nn.Dropout(drop) if drop > 0 else nn.Identity()
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)),
                                  requires_grad=True) if layer_scale_init_value > 0 else 1.
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.norm(x.permute(0, 2, 1)).permute(0, 2, 1)  # (B, L, C) -> (B, C, L)
        x = self.dwconv(x)
        x = self.f(x)
        B, C, L = x.size()
        x1, x2 = x.reshape(B, 2, int(C // 2), L).unbind(1)
        x = self.act(x1) + x2 if self.mode == "sum" else self.act(x1) * x2
        x = self.g(x)
        x = self.dropout(x)
        x = input + self.drop_path(self.gamma.view(1, -1, 1) * x)
        return x


class WTSynNet(nn.Module):
    def __init__(self, in_chans=1, num_classes=8,
                 depth=12, dim=384, drop_path_rate=0.,
                 layer_scale_init_value=1e-6, head_init_scale=1.,
                 wt_levels_list=(1, 1, 1, 1), wt_type='db2', **kwargs):
        super().__init__()
        assert len(wt_levels_list) == depth
        self.num_classes = num_classes
        self.stem = nn.Conv1d(in_chans, dim, kernel_size=16, stride=16)
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.Sequential(*[
            Block(dim=dim, drop_path=dp_rates[i], layer_scale_init_value=layer_scale_init_value,
                  wt_levels=wt_levels_list[i], wt_type=wt_type)
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, self.num_classes)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)  # (B, C, L)
        x = self.blocks(x)
        x = self.norm(x.mean([2]))
        x = self.head(x)
        return x

@register_model
def WTSynNet_d12_w64(pretrained=False, **kwargs):  #ref:0.2  trans:0.3
    model = WTSynNet(depth=4, dim=64, mode="mul",wt_levels_list=(2,2,1,1),drop_path_rate=0.2, **kwargs)
    return model

