import torch
from torch import nn
from modules.emb_position import *
from modules.datten import *
import numpy as np
from modules.nystrom_attention import NystromAttention
from modules.datten import DAttention
from timm.models.layers import DropPath
from models.vmamba import CrossMambaFusionBlock
import math


class GraphRegionAttention(nn.Module):
    def __init__(self, hidden_dim, drop=0.0, k=7, gamma=0.5, num_gnn_layers=3,
                 use_feature_sim=True, alpha=0.5):  # 新增参数
        super().__init__()
        self.hidden_dim = hidden_dim
        self.k = k
        self.gamma = gamma
        self.use_feature_sim = use_feature_sim
        self.alpha = alpha  # 平衡空间和特征相似度

        # GNN层
        self.gnn_layers = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_gnn_layers)
        ])
        self.dropout = nn.Dropout(drop)
        self.act = nn.GELU()

    def build_adjacency_matrix(self, x, region_size, device):
        """
        结合空间位置和特征相似度构建邻接矩阵
        x: (num_regions, region_size*region_size, C)
        """
        num_regions, num_nodes, C = x.shape

        # 1. 生成网格坐标
        coords = torch.zeros((num_nodes, 2), device=device)
        idx = 0
        for i in range(region_size):
            for j in range(region_size):
                coords[idx] = torch.tensor([i, j], dtype=torch.float32)
                idx += 1

        # 2. 计算空间距离
        diff = coords.unsqueeze(1) - coords.unsqueeze(0)
        distance_matrix = torch.norm(diff, dim=2)
        max_dist = torch.max(distance_matrix)
        if max_dist > 0:
            distance_matrix = distance_matrix / max_dist
        spatial_similarity = torch.exp(-self.gamma * distance_matrix ** 2)

        # 3. 如果使用特征相似度，则结合两者
        if self.use_feature_sim:
            # 对每个 region 分别计算特征相似度
            adjacency_matrices = []
            for r in range(num_regions):
                features = x[r]  # (num_nodes, C)

                # 计算余弦相似度
                features_norm = features / (features.norm(dim=1, keepdim=True) + 1e-8)
                feature_similarity = torch.mm(features_norm, features_norm.t())
                feature_similarity = (feature_similarity + 1) / 2  # 归一化到 [0, 1]

                # 结合空间和特征相似度
                combined_similarity = self.alpha * spatial_similarity + (1 - self.alpha) * feature_similarity

                # 选择 top-k 邻居
                k_neighbors = min(self.k + 1, num_nodes)
                _, top_k_indices = torch.topk(combined_similarity, k=k_neighbors, dim=1)

                # 构建稀疏邻接矩阵
                adj_matrix = torch.zeros((num_nodes, num_nodes), device=device)
                for i in range(num_nodes):
                    adj_matrix[i, top_k_indices[i, 1:]] = combined_similarity[i, top_k_indices[i, 1:]]

                adjacency_matrices.append(adj_matrix)

            return torch.stack(adjacency_matrices, dim=0)  # (num_regions, num_nodes, num_nodes)
        else:
            # 只使用空间相似度
            k_neighbors = min(self.k + 1, num_nodes)
            _, top_k_indices = torch.topk(spatial_similarity, k=k_neighbors, dim=1)

            adjacency_matrix = torch.zeros((num_nodes, num_nodes), device=device)
            for i in range(num_nodes):
                adjacency_matrix[i, top_k_indices[i, 1:]] = spatial_similarity[i, top_k_indices[i, 1:]]

            return adjacency_matrix.unsqueeze(0).expand(num_regions, -1, -1)

    def forward(self, x):
        """
        x: (num_regions, region_size*region_size, C)
        return: (num_regions, region_size*region_size, C)
        """
        num_regions, num_nodes, C = x.shape
        region_size = int(np.sqrt(num_nodes))

        # 构建邻接矩阵
        adj_matrices = self.build_adjacency_matrix(x, region_size, x.device)  # (num_regions, num_nodes, num_nodes)

        # 归一化邻接矩阵（对每个 region）
        norm_adj_list = []
        for r in range(num_regions):
            adj_matrix = adj_matrices[r]
            adj_with_self = adj_matrix + torch.eye(num_nodes, device=x.device)
            deg = adj_with_self.sum(dim=1)
            deg_inv_sqrt = torch.pow(deg, -0.5)
            deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
            norm_adj = deg_inv_sqrt.unsqueeze(1) * adj_with_self * deg_inv_sqrt.unsqueeze(0)
            norm_adj_list.append(norm_adj)

        norm_adj = torch.stack(norm_adj_list, dim=0)  # (num_regions, num_nodes, num_nodes)

        # GNN 传播
        h = x
        for i, (gnn_layer, norm) in enumerate(zip(self.gnn_layers, self.norms)):
            # 图卷积
            h_agg = torch.bmm(norm_adj, h)  # 使用 bmm 进行批量矩阵乘法
            h_agg = gnn_layer(h_agg)
            h_agg = norm(h_agg)
            if i < len(self.gnn_layers) - 1:
                h_agg = self.act(h_agg)
            h_agg = self.dropout(h_agg)
            h = h + h_agg  # 残差连接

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
    """
    Args:
        x: (B, H, W, C)
        region_size (int): region size
    Returns:
        regions: (num_regions*B, region_size, region_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // region_size, region_size, W // region_size, region_size, C)
    regions = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, region_size, region_size, C)
    return regions


def region_reverse(regions, region_size, H, W):
    """
    Args:
        regions: (num_regions*B, region_size, region_size, C)
        region_size (int): Window size
        H (int): Height of image
        W (int): Width of image
    Returns:
        x: (B, H, W, C)
    """
    B = int(regions.shape[0] / (H * W / region_size / region_size))
    x = regions.view(B, H // region_size, W // region_size, region_size, region_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class RegionAttntion(nn.Module):
    def __init__(self, dim, head_dim=None, num_heads=8, region_size=0, qkv_bias=True, qk_scale=None, drop=0.,
                 attn_drop=0., region_num=8, epeg=False, min_region_num=0, min_region_ratio=0.,
                 region_attn='native', epeg_k=15, **kwargs):
        super().__init__()

        self.dim = dim
        self.num_heads = num_heads
        self.region_size = region_size if region_size > 0 else None
        self.region_num = region_num
        self.min_region_num = min_region_num
        self.min_region_ratio = min_region_ratio

        # 使用图神经网络替代VMamba
        self.attn = GraphRegionAttention(
            hidden_dim=dim,
            drop=drop,
            k=7,  # k近邻数量
            gamma=0.5,  # 空间相似度衰减系数
            num_gnn_layers=3  # GNN层数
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

        # padding
        x, H, W, add_length, region_num, region_size = self.padding(x)

        x = x.view(B, H, W, C)

        # partition regions
        x_regions = region_partition(x, region_size)
        x_regions = x_regions.view(-1, region_size * region_size, C)

        # R-MSA with VMamba
        attn_regions = self.attn(x_regions)

        # merge regions
        attn_regions = attn_regions.view(-1, region_size, region_size, C)
        x = region_reverse(attn_regions, region_size, H, W)
        x = x.view(B, H * W, C)

        if add_length > 0:
            x = x[:, :-add_length]

        return x


class CrossRegionAttntion(nn.Module):
    def __init__(self, dim, head_dim=None, num_heads=8, region_size=0, qkv_bias=True, qk_scale=None, drop=0.,
                 attn_drop=0., region_num=8, epeg=False, min_region_num=0, min_region_ratio=0., crmsa_k=3,
                 crmsa_mlp=False, region_attn='native', **kwargs):
        super().__init__()

        self.dim = dim
        self.num_heads = num_heads
        self.region_size = region_size if region_size > 0 else None
        self.region_num = region_num
        self.min_region_num = min_region_num
        self.min_region_ratio = min_region_ratio

        # 使用图神经网络替代VMamba
        self.attn = GraphRegionAttention(
            hidden_dim=dim,
            drop=drop,
            k=7,
            gamma=0.5,
            num_gnn_layers=3
        )

        self.crmsa_mlp = crmsa_mlp
        if crmsa_mlp:
            self.phi = [nn.Linear(self.dim, self.dim // 4, bias=False)]
            self.phi += [nn.Tanh()]
            self.phi += [nn.Linear(self.dim // 4, crmsa_k, bias=False)]
            self.phi = nn.Sequential(*self.phi)
        else:
            self.phi = nn.Parameter(torch.empty((self.dim, crmsa_k)))
            nn.init.kaiming_uniform_(self.phi, a=math.sqrt(5))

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

        # padding
        x, H, W, add_length, region_num, region_size = self.padding(x)
        x = x.view(B, H, W, C)

        # partition regions
        x_regions = region_partition(x, region_size)
        x_regions = x_regions.view(-1, region_size * region_size, C)

        # CR-MSA
        if self.crmsa_mlp:
            logits = self.phi(x_regions).transpose(1, 2)
        else:
            logits = torch.einsum("w p c, c n -> w p n", x_regions, self.phi).transpose(1, 2)

        combine_weights = logits.softmax(dim=-1)
        dispatch_weights = logits.softmax(dim=1)

        logits_min, _ = logits.min(dim=-1)
        logits_max, _ = logits.max(dim=-1)
        dispatch_weights_mm = (logits - logits_min.unsqueeze(-1)) / (
                    logits_max.unsqueeze(-1) - logits_min.unsqueeze(-1) + 1e-8)

        attn_regions = torch.einsum("w p c, w n p -> w n p c", x_regions, combine_weights).sum(dim=-2).transpose(0, 1)

        # 使用 VMamba
        attn_regions = self.attn(attn_regions).transpose(0, 1)

        attn_regions = torch.einsum("w n c, w n p -> w n p c", attn_regions, dispatch_weights_mm)
        attn_regions = torch.einsum("w n p c, w n p -> w n p c", attn_regions, dispatch_weights).sum(dim=1)

        # merge regions
        attn_regions = attn_regions.view(-1, region_size, region_size, C)
        x = region_reverse(attn_regions, region_size, H, W)
        x = x.view(B, H * W, C)

        if add_length > 0:
            x = x[:, :-add_length]

        return x


class TransLayer(nn.Module):
    def __init__(self, norm_layer=nn.LayerNorm, dim=512, head=8, drop_out=0.1, drop_path=0., ffn=False, ffn_act='gelu',
                 mlp_ratio=4., trans_dim=64, attn='rmsa', n_region=4, epeg=False, region_size=0, min_region_num=0,
                 min_region_ratio=0, qkv_bias=True, crmsa_k=3, epeg_k=15, **kwargs):
        super().__init__()

        self.norm = norm_layer(dim)
        self.norm2 = norm_layer(dim) if ffn else nn.Identity()

        if attn == 'ntrans':
            self.attn = NystromAttention(
                dim=dim,
                dim_head=trans_dim,
                heads=head,
                num_landmarks=256,
                pinv_iterations=6,
                residual=True,
                dropout=drop_out
            )
        elif attn == 'rmsa':
            self.attn = RegionAttntion(
                dim=dim,
                num_heads=head,
                drop=drop_out,
                region_num=n_region,
                head_dim=dim // head,
                epeg=epeg,
                region_size=region_size,
                min_region_num=min_region_num,
                min_region_ratio=min_region_ratio,
                qkv_bias=qkv_bias,
                epeg_k=epeg_k,
                **kwargs
            )
        elif attn == 'crmsa':
            self.attn = CrossRegionAttntion(
                dim=dim,
                num_heads=head,
                drop=drop_out,
                region_num=n_region,
                head_dim=dim // head,
                epeg=epeg,
                region_size=region_size,
                min_region_num=min_region_num,
                min_region_ratio=min_region_ratio,
                qkv_bias=qkv_bias,
                crmsa_k=crmsa_k,
                **kwargs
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

        # CR-MSA
        self.cr_msa = TransLayer(dim=mlp_dim, head=crmsa_heads, drop_out=drop_out, drop_path=drop_path, ffn=ffn,
                                 ffn_act=ffn_act, mlp_ratio=mlp_ratio, trans_dim=trans_dim, attn='crmsa',
                                 qkv_bias=qkv_bias, crmsa_k=crmsa_k, crmsa_mlp=crmsa_mlp,
                                 **kwargs) if cr_msa else nn.Identity()

        # only for ablation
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
        # for N,C
        if len(x.shape) == 2:
            x = x.unsqueeze(0)
            shape_len = 2
        # for B,C,H,W
        if len(x.shape) == 4:
            x = x.reshape(x.size(0), x.size(1), -1)
            x = x.transpose(1, 2)
            shape_len = 4

        batch, num_patches, C = x.shape
        x_shortcut = x

        # PEG/PPEG
        if self.pos_pos == -1:
            x = self.pos_embedding(x)

        # R-MSA within region
        for i, layer in enumerate(self.layers.children()):
            if i == 1 and self.pos_pos == 0:
                x = self.pos_embedding(x)
            x = layer(x)

        x = x + x_shortcut

        return x


class VMambaEncoder(nn.Module):
    """使用VMamba的编码器，单模态输入"""

    def __init__(self, mlp_dim=512, n_layers=1, d_state=16, drop_path=0.1, drop_out=0.1):
        super(VMambaEncoder, self).__init__()
        self.norm = nn.LayerNorm(mlp_dim)

        # 使用修改后的CrossMambaFusionBlock
        self.layers = nn.ModuleList([
            CrossMambaFusionBlock(
                hidden_dim=mlp_dim,
                drop_path=drop_path,
                attn_drop_rate=drop_out,
                d_state=d_state,
                ssm_ratio=1.0,
                mlp_ratio=0.0,
                drop=drop_out
            ) for _ in range(n_layers)
        ])

    def forward(self, x):
        """
        x: (B, L, C) 单个输入
        return: (B, L, C)
        """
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

        # RRT encoder (区域注意力)
        self.onliner_encoder = RRTEncoder(mlp_dim=mlp_dim, pos_pos=pos_pos, pos=pos, peg_k=peg_k, attn=attn,
                                          region_num=region_num, n_layers=n_layers, n_heads=n_heads,
                                          drop_path=drop_path, drop_out=trans_dropout, ffn=ffn, ffn_act=ffn_act,
                                          mlp_ratio=mlp_ratio, trans_dim=trans_dim, epeg=epeg,
                                          min_region_num=min_region_num, qkv_bias=qkv_bias, **kwargs)

        # VMamba encoder (替换 MambaMIL)
        self.onlinecr_encoder = VMambaEncoder(
            mlp_dim=mlp_dim,
            n_layers=vmamba_layers,
            d_state=d_state,
            drop_path=drop_path,
            drop_out=trans_dropout
        )

        self.proj = nn.Linear(mlp_dim * 2, mlp_dim)

        self.pool_fn = DAttention(mlp_dim, da_act, gated=da_gated, bias=da_bias,
                                  dropout=da_dropout) if pool == 'attn' else nn.AdaptiveAvgPool1d(1)

        self.predictor = nn.Linear(mlp_dim, n_classes)

        self.apply(initialize_weights)

    def forward(self, x, return_attn=False, no_norm=False):
        # RRT encoder (区域注意力)
        xr = self.onliner_encoder(x)
        x_shortcut = xr

        # VMamba encoder (跨尺度序列建模)
        xcr = self.onlinecr_encoder(xr)

        # 残差连接
        xcr = xcr + x_shortcut
        xcr = self.norm(xcr)

        # feature aggregation
        if return_attn:
            xcr, a = self.pool_fn(xcr, return_attn=True, no_norm=no_norm)
        else:
            xcr = self.pool_fn(xcr)

        # prediction
        logits = self.predictor(xcr)

        if return_attn:
            return logits, a
        else:
            return logits


if __name__ == "__main__":
    x = torch.rand(1, 100, 1024)
    x_rrt = torch.rand(1, 100, 512)

    # RRT+VMamba
    rrt_mil = RRTMIL(n_classes=2, epeg_k=15, crmsa_k=3, vmamba_layers=1, d_state=16)
    x = rrt_mil(x)  # 1,N,D -> 1,C

    # rrt
    rrt = RRTEncoder(mlp_dim=512, epeg_k=15, crmsa_k=3)
    x_rrt = rrt(x_rrt)  # 1,N,512 -> 1,N,512

    print(x.size())
    print(x_rrt.size())