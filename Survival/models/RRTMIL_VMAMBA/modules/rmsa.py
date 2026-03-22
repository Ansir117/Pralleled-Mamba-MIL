import torch
from torch import nn
#from modules.emb_position import *
#from modules.datten import *
from emb_position import *
from datten import *
from vmamba import CrossMambaFusionBlock
import numpy as np
from nystrom_attention import NystromAttention
#from modules.datten import DAttention
from timm.models.layers import DropPath
#from models.vmamba import CrossMambaFusionBlock
import math
import torch.nn.functional as F


class GraphRegionAttention(nn.Module):
    """使用gradient checkpointing的高效版本"""

    def __init__(self, hidden_dim, drop=0.0, k=3, **kwargs):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.k = k

        self.W_head = nn.Linear(hidden_dim, hidden_dim)
        self.W_tail = nn.Linear(hidden_dim, hidden_dim)
        self.linear = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(drop)
        self.scale = hidden_dim ** -0.5

    def compute_attention_block(self, e_h, e_t, start_idx, end_idx, k):
        """单个块的注意力计算（用于checkpoint）"""
        chunk_size = end_idx - start_idx
        e_h_chunk = e_h[:, start_idx:end_idx]  # (B, chunk, C)

        # 只计算这个chunk
        sim = (e_h_chunk * self.scale) @ e_t.transpose(-2, -1)  # (B, chunk, N)
        topk_val, topk_idx = torch.topk(sim, k=k, dim=-1)  # (B, chunk, k)

        return topk_val, topk_idx

    def forward(self, x):
        """
        x: (num_regions, num_nodes, C)
        """
        B, N, C = x.shape
        k = min(self.k, N)

        # 归一化
        x_norm = x - x.mean(dim=1, keepdim=True)

        # 投影
        e_h = self.W_head(x_norm)
        e_t = self.W_tail(x_norm)

        # 使用非常小的chunk来分块计算
        chunk_size = 50  # 更小的chunk
        all_topk_idx = []
        all_topk_val = []

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)

            # 使用checkpoint节省显存
            if self.training:
                topk_val, topk_idx = torch.utils.checkpoint.checkpoint(
                    self.compute_attention_block,
                    e_h, e_t, start, end, k,
                    use_reentrant=False
                )
            else:
                topk_val, topk_idx = self.compute_attention_block(
                    e_h, e_t, start, end, k
                )

            all_topk_idx.append(topk_idx)
            all_topk_val.append(topk_val)

        topk_idx = torch.cat(all_topk_idx, dim=1)  # (B, N, k)
        topk_val = torch.cat(all_topk_val, dim=1)  # (B, N, k)

        # 使用advanced indexing收集邻居（避免expand大张量）
        B, N, k = topk_idx.shape
        batch_idx = torch.arange(B, device=topk_idx.device).view(B, 1, 1).expand(-1, N, k)
        neighbors = e_t[batch_idx, topk_idx]  # (B, N, k, C) - 高效！

        # 注意力聚合
        attn_weights = F.softmax(topk_val, dim=-1).unsqueeze(-1)  # (B, N, k, 1)
        e_Nh = (attn_weights * neighbors).sum(dim=2)  # (B, N, C)

        # 清理
        del neighbors, attn_weights, batch_idx

        # 简单聚合（避免复杂的bi-interaction）
        h = e_h + e_Nh
        h = self.linear(h)
        h = F.gelu(h)
        h = self.dropout(h)
        h = self.norm(h + x)

        return h


def initialize_weights(module):
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.ReLU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def region_partition(x, region_size):
    B, H, W, C = x.shape
    x = x.view(B, H // region_size, region_size, W // region_size, region_size, C)
    regions = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, region_size, region_size, C)
    return regions


def region_reverse(regions, region_size, H, W):
    B = int(regions.shape[0] / (H * W / region_size / region_size))
    x = regions.view(B, H // region_size, W // region_size, region_size, region_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class RegionAttntion(nn.Module):
    def __init__(self, dim, head_dim=None, num_heads=8, region_size=0, qkv_bias=True, qk_scale=None, drop=0.,
                 attn_drop=0., region_num=4, epeg=False, min_region_num=0, min_region_ratio=0.,
                 region_attn='native', epeg_k=15, **kwargs):
        super().__init__()

        self.dim = dim
        self.num_heads = num_heads
        self.region_size = region_size if region_size > 0 else None
        self.region_num = region_num
        self.min_region_num = min_region_num
        self.min_region_ratio = min_region_ratio

        # 串行版本：k=3
        self.attn = GraphRegionAttention(
            hidden_dim=dim,
            drop=drop,
            k=3
        )

    def padding(self, x):
        B, L, C = x.shape
        if self.region_size is not None:
            H, W = int(np.ceil(np.sqrt(L))), int(np.ceil(np.sqrt(L)))
            _n = -H % self.region_size
            H, W = H + _n, W + _n
            region_num = int(H // self.region_size)
            region_size = self.region_size
        else:
            H, W = int(np.ceil(np.sqrt(L))), int(np.ceil(np.sqrt(L)))
            _n = -H % self.region_num
            H, W = H + _n, W + _n
            region_size = int(H // self.region_num)
            region_num = self.region_num

        add_length = H * W - L

        if (add_length > L / (self.min_region_ratio + 1e-8) or L < self.min_region_num):
            H, W = int(np.ceil(np.sqrt(L))), int(np.ceil(np.sqrt(L)))
            _n = -H % 2
            H, W = H + _n, W + _n
            add_length = H * W - L
            region_size = H
        if add_length > 0:
            x = torch.cat([x, torch.zeros((B, add_length, C), device=x.device)], dim=1)

        return x, H, W, add_length, region_num, region_size

    def forward(self, x, return_attn=False):
        B, L, C = x.shape
        x, H, W, add_length, region_num, region_size = self.padding(x)
        x = x.view(B, H, W, C)
        x_regions = region_partition(x, region_size)
        x_regions = x_regions.view(-1, region_size * region_size, C)
        attn_regions = self.attn(x_regions)
        attn_regions = attn_regions.view(-1, region_size, region_size, C)
        x = region_reverse(attn_regions, region_size, H, W)
        x = x.view(B, H * W, C)
        if add_length > 0:
            x = x[:, :-add_length]
        if return_attn:
            return x, None
        else:
            return x


class CrossRegionAttntion(nn.Module):
    def __init__(self, dim, region_size=0, num_heads=8, qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 region_num=4, min_region_num=0, min_region_ratio=0, epeg=False, **kwargs):
        super().__init__()

        self.dim = dim
        self.num_heads = num_heads
        self.region_size = region_size if region_size > 0 else None
        self.region_num = region_num
        self.min_region_num = min_region_num
        self.min_region_ratio = min_region_ratio

        # 串行版本：k=3
        self.attn = GraphRegionAttention(
            hidden_dim=dim,
            drop=drop,
            k=3
        )

    def padding(self, x):
        B, L, C = x.shape
        if self.region_size is not None:
            H, W = int(np.ceil(np.sqrt(L))), int(np.ceil(np.sqrt(L)))
            _n = -H % self.region_size
            H, W = H + _n, W + _n
            region_num = int(H // self.region_size)
            region_size = self.region_size
        else:
            H, W = int(np.ceil(np.sqrt(L))), int(np.ceil(np.sqrt(L)))
            _n = -H % self.region_num
            H, W = H + _n, W + _n
            region_size = int(H // self.region_num)
            region_num = self.region_num

        add_length = H * W - L

        if (add_length > L / (self.min_region_ratio + 1e-8) or L < self.min_region_num):
            H, W = int(np.ceil(np.sqrt(L))), int(np.ceil(np.sqrt(L)))
            _n = -H % 2
            H, W = H + _n, W + _n
            add_length = H * W - L
            region_size = H
        if add_length > 0:
            x = torch.cat([x, torch.zeros((B, add_length, C), device=x.device)], dim=1)

        return x, H, W, add_length, region_num, region_size

    def forward(self, x, return_attn=False):
        B, L, C = x.shape
        x, H, W, add_length, region_num, region_size = self.padding(x)
        x = x.view(B, H, W, C)
        x_regions = region_partition(x, region_size)
        x_regions_pooled = x_regions.view(B, region_num * region_num, region_size * region_size, C).mean(dim=2)
        x_cross = self.attn(x_regions_pooled)
        x_cross_expanded = x_cross.unsqueeze(2).expand(-1, -1, region_size * region_size, -1)
        x_cross_expanded = x_cross_expanded.reshape(B, region_num, region_num, region_size, region_size, C)
        x_cross_expanded = x_cross_expanded.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, C)
        x = x_cross_expanded.view(B, H * W, C)
        if add_length > 0:
            x = x[:, :-add_length]
        if return_attn:
            return x, None
        else:
            return x


class TransLayer(nn.Module):
    def __init__(self, dim=512, head=8, drop_out=0.1, drop_path=0., ffn=False, ffn_act='gelu', mlp_ratio=4.,
                 trans_dim=64, attn='rmsa', n_region=8, epeg=False, region_size=0, min_region_num=0,
                 min_region_ratio=0, qkv_bias=True, crmsa_k=3, **kwargs):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        if attn == 'rmsa':
            self.attn = RegionAttntion(
                dim=dim, num_heads=head, region_num=n_region, drop=drop_out, epeg=epeg,
                region_size=region_size, min_region_num=min_region_num,
                min_region_ratio=min_region_ratio, qkv_bias=qkv_bias, **kwargs
            )
        elif attn == 'crmsa':
            self.attn = CrossRegionAttntion(
                dim=dim, num_heads=head, region_num=n_region, drop=drop_out, epeg=epeg,
                region_size=region_size, min_region_num=min_region_num,
                min_region_ratio=min_region_ratio, qkv_bias=qkv_bias, crmsa_k=crmsa_k, **kwargs
            )
        else:
            raise NotImplementedError

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.ffn = ffn
        act_layer = nn.GELU if ffn_act == 'gelu' else nn.ReLU
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer,
                       drop=drop_out) if ffn else nn.Identity()

    def forward(self, x, need_attn=False):
        x, attn = self.forward_trans(x, need_attn=need_attn)
        if need_attn:
            return x, attn
        else:
            return x

    def forward_trans(self, x, need_attn=False):
        attn = None
        if need_attn:
            z, attn = self.attn(self.norm(x), return_attn=need_attn)
        else:
            z = self.attn(self.norm(x))
        x = x + self.drop_path(z)
        if self.ffn:
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x, attn


class RRTEncoder(nn.Module):
    def __init__(self, mlp_dim=512, pos_pos=0, pos='none', peg_k=7, attn='rmsa', region_num=8, drop_out=0.1, n_layers=2,
                 n_heads=8, drop_path=0., ffn=False, ffn_act='gelu', mlp_ratio=4., trans_dim=64, epeg=True, epeg_k=15,
                 region_size=0, min_region_num=0, min_region_ratio=0, qkv_bias=True, peg_bias=True, peg_1d=False,
                 cr_msa=True, crmsa_k=3, all_shortcut=False, crmsa_mlp=False, crmsa_heads=8, need_init=False, **kwargs):
        super(RRTEncoder, self).__init__()
        self.final_dim = mlp_dim
        self.norm = nn.LayerNorm(self.final_dim)
        self.all_shortcut = all_shortcut

        self.layers = []
        for i in range(n_layers - 1):
            self.layers += [
                TransLayer(dim=mlp_dim, head=n_heads, drop_out=drop_out, drop_path=drop_path, ffn=ffn, ffn_act=ffn_act,
                           mlp_ratio=mlp_ratio, trans_dim=trans_dim, attn=attn, n_region=region_num, epeg=epeg,
                           region_size=region_size, min_region_num=min_region_num, min_region_ratio=min_region_ratio,
                           qkv_bias=qkv_bias, epeg_k=epeg_k, **kwargs)]
        self.layers = nn.Sequential(*self.layers)

        self.cr_msa = TransLayer(dim=mlp_dim, head=crmsa_heads, drop_out=drop_out, drop_path=drop_path, ffn=ffn,
                                 ffn_act=ffn_act, mlp_ratio=mlp_ratio, trans_dim=trans_dim, attn='crmsa',
                                 qkv_bias=qkv_bias, crmsa_k=crmsa_k, crmsa_mlp=crmsa_mlp,
                                 **kwargs) if cr_msa else nn.Identity()

        if pos == 'ppeg':
            self.pos_embedding = PPEG(dim=mlp_dim, k=peg_k, bias=peg_bias, conv_1d=peg_1d)
        elif pos == 'sincos':
            self.pos_embedding = SINCOS(embed_dim=mlp_dim)
        elif pos == 'peg':
            self.pos_embedding = PEG(mlp_dim, k=peg_k, bias=peg_bias, conv_1d=peg_1d)
        else:
            self.pos_embedding = nn.Identity()

        self.pos_pos = pos_pos

        if need_init:
            self.apply(initialize_weights)

    def forward(self, x):
        shape_len = 3
        if len(x.shape) == 2:
            x = x.unsqueeze(0)
            shape_len = 2
        if len(x.shape) == 4:
            x = x.reshape(x.size(0), x.size(1), -1)
            x = x.transpose(1, 2)
            shape_len = 4

        batch, num_patches, C = x.shape
        x_shortcut = x

        if self.pos_pos == -1:
            x = self.pos_embedding(x)

        for i, layer in enumerate(self.layers.children()):
            if i == 1 and self.pos_pos == 0:
                x = self.pos_embedding(x)
            x = layer(x)

        x = x + x_shortcut
        return x


class VMambaEncoder(nn.Module):
    def __init__(self, mlp_dim=512, n_layers=1, d_state=16, drop_path=0.1, drop_out=0.1):
        super(VMambaEncoder, self).__init__()
        self.norm = nn.LayerNorm(mlp_dim)
        self.layers = nn.ModuleList([
            CrossMambaFusionBlock(
                hidden_dim=mlp_dim, drop_path=drop_path, attn_drop_rate=drop_out,
                d_state=d_state, ssm_ratio=1.0, mlp_ratio=0.0, drop=drop_out
            ) for _ in range(n_layers)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return x


class RRTMIL(nn.Module):
    def __init__(self, input_dim=1024, mlp_dim=512, act='relu', n_classes=2, dropout=0.25, pos_pos=0, pos='none',
                 peg_k=7, attn='rmsa', pool='attn', region_num=4, n_layers=2, n_heads=8, drop_path=0., da_act='relu',
                 trans_dropout=0.1, ffn=False, ffn_act='gelu', mlp_ratio=4., da_gated=False, da_bias=False,
                 da_dropout=False, trans_dim=64, epeg=True, min_region_num=0, qkv_bias=True,
                 vmamba_layers=1, d_state=16, **kwargs):
        super(RRTMIL, self).__init__()
        self.min_region_num = min_region_num
        self.min_region_ratio = 0.0

        self.patch_to_emb = [nn.Linear(input_dim, 512)]

        if act.lower() == 'relu':
            self.patch_to_emb += [nn.ReLU()]
        elif act.lower() == 'gelu':
            self.patch_to_emb += [nn.GELU()]

        self.region_size = None
        self.norm = nn.LayerNorm(512)
        self.dp = nn.Dropout(dropout) if dropout > 0. else nn.Identity()
        self.region_num = region_num
        self.patch_to_emb = nn.Sequential(*self.patch_to_emb)

        self.onliner_encoder = RRTEncoder(mlp_dim=mlp_dim, pos_pos=pos_pos, pos=pos, peg_k=peg_k, attn=attn,
                                          region_num=region_num, n_layers=n_layers, n_heads=n_heads,
                                          drop_path=drop_path, drop_out=trans_dropout, ffn=ffn, ffn_act=ffn_act,
                                          mlp_ratio=mlp_ratio, trans_dim=trans_dim, epeg=epeg,
                                          min_region_num=min_region_num, qkv_bias=qkv_bias, **kwargs)

        self.onlinecr_encoder = VMambaEncoder(
            mlp_dim=mlp_dim, n_layers=vmamba_layers, d_state=d_state,
            drop_path=drop_path, drop_out=trans_dropout
        )

        self.proj = nn.Linear(mlp_dim * 2, mlp_dim)
        self.pool_fn = DAttention(mlp_dim, da_act, gated=da_gated, bias=da_bias,
                                  dropout=da_dropout) if pool == 'attn' else nn.AdaptiveAvgPool1d(1)
        self.predictor = nn.Linear(mlp_dim, n_classes)
        self.apply(initialize_weights)

    def forward(self, x, return_attn=False, no_norm=False):
        xr = self.onliner_encoder(x)
        x_shortcut = xr
        xcr = self.onlinecr_encoder(xr)
        xcr = xcr + x_shortcut
        xcr = self.norm(xcr)

        if return_attn:
            xcr, a = self.pool_fn(xcr, return_attn=True, no_norm=no_norm)
        else:
            xcr = self.pool_fn(xcr)

        logits = self.predictor(xcr)

        if return_attn:
            return logits, a
        else:
            return logits


if __name__ == "__main__":
    x = torch.rand(1, 100, 1024)
    rrt_mil = RRTMIL(n_classes=2, epeg_k=15, crmsa_k=3, vmamba_layers=1, d_state=16)
    x = rrt_mil(x)
    print(x.size())