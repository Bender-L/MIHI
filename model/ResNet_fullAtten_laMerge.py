import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange


from model.MIHI import Multi_scale_Interation_Network


class Attention(nn.Module):
    def __init__(self, keep_threshold=False):
        super(Attention, self).__init__()
        self.keep_threshold = keep_threshold

    def forward(self, x, w, b):
        gamma = x.shape[1]
        out_alpha = F.linear(x, w, b)

        out = torch.sqrt((out_alpha ** 2).sum(dim=2))
        alpha = out / out.sum(dim=1, keepdim=True).expand_as(out)
        if self.keep_threshold:
            alpha = F.relu(alpha - .1 / float(gamma))
        alpha = alpha / alpha.sum(dim=1, keepdim=True).expand_as(alpha)

        alpha1 = alpha * 10

        out = alpha1.unsqueeze(dim=2).expand_as(x) * x
        out = out.sum(dim=1)
        out = F.linear(out, w, b)

        alpha = alpha.squeeze(dim=0).detach()
        return out, alpha, out_alpha.squeeze(dim=0)


class net_up_aa(nn.Module):
    def __init__(self, block=None, num_blocks=None, num_classes=2, keep_patch_threshold=True,
                 dim_fectures=288, top_patch_num=None):
        super(net_up_aa, self).__init__()
        self.linear = nn.Linear(dim_fectures, num_classes)
        self.feature_extractor = Multi_scale_Interation_Network(weight=self.linear.weight, bias=self.linear.bias)
        self.num_classes = num_classes

    def forward(self, x, patch_alpha):
        bag_embed, patch_weight, y_patch, cell_weight, y_cell = self.feature_extractor(x)
        y_bag = self.linear(bag_embed)
        return y_bag, bag_embed, patch_weight, y_patch, cell_weight, y_cell


class MIL(nn.Module):
    def __init__(self, dim_fectures=512, num_classes=2, num_hidden_unit=32, keep_threshold=True):
        super(MIL, self).__init__()
        self.linear0 = nn.Linear(dim_fectures, num_hidden_unit)
        self.linear1 = nn.Linear(num_hidden_unit, num_classes)
        self.attention = Attention(keep_threshold=keep_threshold)

    def forward(self, x):
        x = F.linear(x, self.linear0.weight, self.linear0.bias)
        return self.attention(x, self.linear1.weight, self.linear1.bias)


class MIGI(nn.Module):
    def __init__(self, num_classes=2, dim_fectures=288, num_hidden_unit=32, keep_bag_threshold=True,
                 keep_patch_threshold=True, top_patch_num=None):
        super(MIGI, self).__init__()
        self.upstream = net_up_aa(num_classes=num_classes, keep_patch_threshold=keep_patch_threshold,
                                  dim_fectures=dim_fectures, top_patch_num=top_patch_num)
        self.downstream = MIL(dim_fectures=dim_fectures, num_hidden_unit=num_hidden_unit,
                              keep_threshold=keep_bag_threshold)

    def forward(self, x, tag, patch_alpha=-1):
        if tag == 0:
            return self.upstream(x, patch_alpha=patch_alpha)
        else:
            return self.downstream(x)