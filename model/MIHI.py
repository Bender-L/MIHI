from typing import Callable

import torch
from einops.layers.torch import Rearrange
from timm.models.registry import register_model
from timm.models.layers import DropPath, Mlp, trunc_normal_
from timm.models.vision_transformer import _cfg
from torch import Tensor, nn
import torch.nn.functional as F


class SparsePatchGate(nn.Module):
    def __init__(self, num_cell, out_cell, in_dim, hidden_dim, out_dim, lamda=0.1, weight=None, bias=None):
        super().__init__()
        self.cell_linear = nn.Linear(num_cell, out_cell)
        self.down_linear = nn.Linear(in_dim, hidden_dim)
        self.linear = nn.Linear(out_cell * hidden_dim, out_dim)
        self.weight = weight
        self.bias = bias
        self.lamda = lamda

    def forward(self, x):
        gamma = x.shape[1]

        x1 = self.down_linear(x)
        x1 = self.cell_linear(x1.transpose(2, 3)).transpose(2, 3).flatten(-2)
        x1 = self.linear(x1)

        if self.weight is not None:
            out_f = F.linear(x1, self.weight, self.bias)
            out = torch.sqrt((out_f ** 2).sum(2))
        else:
            out = torch.sqrt((x1 ** 2).sum(2))

        out = 1.0 / out
        out_min = out.min(dim=1, keepdim=True)[0]
        out_max = out.max(dim=1, keepdim=True)[0]
        alpha = (out - out_min) / (out_max - out_min + 1e-8)
        alpha = alpha / alpha.sum(1, keepdim=True).expand_as(out)

        alpha_expanded = alpha.unsqueeze(-1).unsqueeze(-1)
        x = x * alpha_expanded * 100

        return x


class Aff(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones([1, 1, dim]))
        self.beta = nn.Parameter(torch.zeros([1, 1, dim]))

    def forward(self, x):
        return x * self.alpha + self.beta


class Attention(nn.Module):
    def __init__(self, w, bias, lamda):
        super(Attention, self).__init__()
        self.w = w
        self.bias = bias
        self.lamda = lamda

    def forward(self, x):
        gamma = x.shape[1]
        out = x.contiguous().view(x.size(0) * x.size(1), x.size(2))
        out_f = F.linear(out, self.w, self.bias)
        out = out_f.view(x.size(0), x.size(1), out_f.size(1))

        out = torch.sqrt((out ** 2).sum(2))

        alpha_01 = out / out.sum(1, keepdim=True).expand_as(out)
        alpha_01 = F.relu(alpha_01 - self.lamda / float(gamma))
        alpha_01 = alpha_01 / alpha_01.sum(1, keepdim=True).expand_as(alpha_01)

        alpha = torch.unsqueeze(alpha_01, dim=2)
        out = alpha.expand_as(x) * x

        return out, out_f, alpha_01


class MLPblock(nn.Module):
    def __init__(self, dim, num_patch, dropout=0., init_values=1e-4, weight=None, bias=None, lamda=0.1):
        super().__init__()
        self.attention = Attention(weight, bias, lamda)
        self.pre_affine = Aff(dim)
        self.token_mix = nn.Sequential(
            Rearrange('b n d -> b d n'),
            nn.Linear(num_patch, num_patch),
            Rearrange('b d n -> b n d'),
        )
        self.ff = Mlp(in_features=dim, hidden_features=int(4.0 * dim), act_layer=nn.GELU, drop=dropout)
        self.post_affine = Aff(dim)
        self.gamma_1 = nn.Parameter(init_values * torch.ones((dim)), requires_grad=True)
        self.gamma_2 = nn.Parameter(init_values * torch.ones((dim)), requires_grad=True)

    def forward(self, x):
        x1 = self.pre_affine(x)
        out1 = x + self.gamma_1 * self.ff(x1)
        out2, out2_f, out2_alpha_01 = self.attention(out1)
        out2 = out1 + out2
        out3 = self.post_affine(out2)
        out3 = out2 + self.gamma_2 * self.token_mix(out3)
        return out3, out2_f, out2_alpha_01


class Affine(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        return self.alpha * x + self.beta

    __call__: Callable[[Tensor], Tensor]


class Cross_single_scale_module(nn.Module):
    def __init__(self, dim, drop=0., drop_path=0., act_layer=nn.GELU, init_values=1e-4, num_patches=196):
        super().__init__()
        self.norm1 = Affine(dim)
        self.attn = nn.Linear(num_patches, num_patches)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = Affine(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(4.0 * dim), act_layer=act_layer, drop=drop)
        self.gamma_1 = nn.Parameter(init_values * torch.ones(dim), requires_grad=True)
        self.gamma_2 = nn.Parameter(init_values * torch.ones(dim), requires_grad=True)

    def forward(self, x):
        x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x).transpose(1, 2)).transpose(1, 2))
        x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        return x


class Cross_multi_scale_module(nn.Module):
    def __init__(self, dim: int, n1: int, n2: int, drop: float = 0., drop_path: float = 0.,
                 act_layer: nn.Module = nn.GELU, init_values: float = 1e-4) -> None:
        super().__init__()
        self.aff = Affine(dim)
        self.attn = nn.Sequential(
            Rearrange("b n1 n2 e -> b n1 e n2"),
            nn.Linear(n2, n2),
            Rearrange("b n1 e n2 -> b n2 e n1"),
            nn.Linear(n1, n1),
            Rearrange("b n2 e n1 -> b n1 n2 e"),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.mlp = nn.Sequential(
            Affine(dim),
            Mlp(dim, 4 * dim, dim, act_layer=act_layer, drop=drop)
        )
        self.gamma1 = nn.Parameter(init_values * torch.ones(dim), requires_grad=True)
        self.gamma2 = nn.Parameter(init_values * torch.ones(dim), requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.drop_path(self.gamma1 * self.attn(self.aff(x)))
        x = x + self.drop_path(self.gamma2 * self.mlp(x))
        return x

    __call__: Callable[[Tensor], Tensor]


class ResDownSample(nn.Module):
    def __init__(self, inputDim, outputDim):
        super().__init__()
        self.downSample = Mlp(inputDim, inputDim // 2, outputDim)
        self.resDownSample = nn.Linear(inputDim, outputDim)

    def forward(self, x):
        identity = self.resDownSample(x)
        x = self.downSample(x)
        x += identity
        return x


class LaMerge(nn.Module):
    def __init__(self, lamda=0, weight=None, bias=None, L21=True):
        super().__init__()
        self.weight = weight
        self.bias = bias
        self.lamda = lamda
        self.L21 = L21

    def forward(self, x):
        B, np, nc, dim = x.shape

        y_cell = F.linear(x, self.weight, self.bias)
        if self.L21:
            out = torch.sqrt((x ** 2).sum(3))
        else:
            out = torch.sqrt((y_cell ** 2).sum(3))

        alpha = out / out.sum(2, keepdim=True).expand_as(out)
        if self.lamda > 0:
            alpha = F.relu(alpha - self.lamda / float(nc))
            alpha = alpha / alpha.sum(2, keepdim=True).expand_as(alpha)

        out = alpha.unsqueeze(-1) * x
        out = out.sum(dim=2)

        return out, alpha, y_cell


class resmlp_fpn_res(nn.Module):
    def __init__(self, img_size: int = 1024, patch_size=(128, 16), num_classes: int = 10, depths=[6, 6],
                 init_scale: float = 0.1, in_chans: int = 3, dims=[288, 288], patch_layers=[2, 1],
                 drop_rate: float = 0., drop_path_rate: float = 0.1, weight=None, bias=None, lamda=0.1, **kwargs) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.patch_size = patch_size
        self.depths = depths
        self.patch_layers = patch_layers

        n1 = (img_size // patch_size[0]) ** 2
        n2 = (patch_size[0] // patch_size[1]) ** 2
        dim = in_chans * patch_size[1] * patch_size[1]

        self.to_patch_embedding = nn.ModuleList([])
        self.blocks = nn.ModuleList([])
        self.cell_linear = nn.Linear(288, num_classes)
        self.pre_atten = SparsePatchGate(n2, 32, dims[0], 72, 288, lamda=0.013, weight=None, bias=None)

        for i in range(len(depths)):
            if i == 0:
                self.to_patch_embedding.append(nn.Sequential(
                    Rearrange("b c (h ph) (w pw) -> b c (h w) ph pw", ph=patch_size[0], pw=patch_size[0]),
                    Rearrange("b c n (h ph) (w pw) -> b n (h w) (c ph pw)", ph=patch_size[1], pw=patch_size[1]),
                    nn.Linear(dim, dims[0])
                ))
            else:
                if dims[i - 1] > dims[i]:
                    self.to_patch_embedding.append(ResDownSample(dims[i - 1], dims[i]))
                else:
                    self.to_patch_embedding.append(nn.Identity())

            if patch_layers[i] > 1:
                for j in range(depths[i]):
                    self.blocks.append(Cross_multi_scale_module(dims[i], n1, n2, drop_rate, drop_path_rate,
                                                               init_values=init_scale))
            else:
                for j in range(depths[i]):
                    if j < 5:
                        self.blocks.append(Cross_single_scale_module(dims[i], drop_rate, drop_path_rate,
                                                                    init_values=init_scale, num_patches=n1))
                    else:
                        self.blocks.append(MLPblock(dims[i], n1, drop_path_rate, init_scale, weight, bias, lamda))

        self.c2pMerge = LaMerge(0, weight, bias, True)
        self.norm = Affine(288)

        self.apply(self.__init_weights)

    def __init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x: Tensor) -> Tensor:
        B = x.shape[0]
        shift = 0
        for i in range(len(self.depths)):
            x = self.to_patch_embedding[i](x)
            if shift == 0:
                x = self.pre_atten(x)
            if i > 0 and self.patch_layers[i - 1] > self.patch_layers[i]:
                x, cell_weight, y_cell = self.c2pMerge(x)
            for j in range(self.depths[i]):
                if i < 1 or j < 5:
                    x = self.blocks[j + shift](x)
                else:
                    x, y_patch_full, patch_full_weight = self.blocks[j + shift](x)
            shift += self.depths[i]

        x = self.norm(x)
        return x.mean(dim=1), patch_full_weight, y_patch_full, cell_weight, y_cell


@register_model
def Multi_scale_Interation_Network(**kwargs):
    model = resmlp_fpn_res(img_size=1024, patch_size=(128, 16), lamda=0.1, **kwargs)
    model.default_cfg = _cfg()
    return model