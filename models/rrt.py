from torch import nn
from modules.emb_position import *
from modules.datten import *
from modules.rmsa import *
from models.vmamba import CrossMambaFusionBlock, VSSBlock
from modules.nystrom_attention import NystromAttention
from modules.datten import DAttention
from timm.models.layers import DropPath


def initialize_weights(module):
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            # ref from huggingface
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.Linear):
            # ref from clam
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
                dim_head=trans_dim,  # dim // 8
                heads=head,
                num_landmarks=256,  # number of landmarks dim // 2
                pinv_iterations=6,
                # number of moore-penrose iterations for approximating pinverse. 6 was recommended by the paper
                residual=True,
                # whether to do an extra residual with the value or not. supposedly faster convergence if turned on
                dropout=drop_out
            )
        elif attn == 'rmsa':
            """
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
            """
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
        # elif attn == 'rrt1d':
        #     self.attn = RegionAttntion1D(
        #         dim=dim,
        #         num_heads=head,
        #         drop=drop_out,
        #         region_num=n_region,
        #         head_dim=trans_dim,
        #         conv=epeg,
        #         **kwargs
        #     )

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

        # FFN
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
        # x = self.norm(x)
        """
        x = self.cr_msa(x)

        if self.all_shortcut:
            x = x+x_shortcut

        x = self.norm(x)

        if shape_len == 2:
            x = x.squeeze(0)
        elif shape_len == 4:
            x = x.transpose(1,2)
            x = x.reshape(batch,C,int(num_patches**0.5),int(num_patches**0.5))
        """
        return x


class VMambaEncoder(nn.Module):
    """使用VMamba的编码器，单倍率输入"""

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


class RRTMIL(nn.Module):
    def __init__(self, input_dim=1024, mlp_dim=512, act='relu', n_classes=2, dropout=0.25,
                 pos_pos=0, pos='none', peg_k=7, attn='rmsa', pool='attn', region_num=4,
                 n_layers=2, n_heads=8, drop_path=0., da_act='relu', trans_dropout=0.1,
                 ffn=False, ffn_act='gelu', mlp_ratio=4., da_gated=False, da_bias=False,
                 da_dropout=False, trans_dim=64, epeg=True, min_region_num=0, qkv_bias=True,
                 vmamba_layers=1, d_state=16, **kwargs):
        super(RRTMIL, self).__init__()
        self.min_region_num = min_region_num
        self.min_region_ratio = 0.0

        # 特征嵌入
        self.patch_to_emb = [nn.Linear(input_dim, mlp_dim)]
        if act.lower() == 'relu':
            self.patch_to_emb += [nn.ReLU()]
        elif act.lower() == 'gelu':
            self.patch_to_emb += [nn.GELU()]
        self.patch_to_emb = nn.Sequential(*self.patch_to_emb)

        self.dp = nn.Dropout(dropout) if dropout > 0. else nn.Identity()
        self.region_num = region_num
        self.region_size = None
        self.norm = nn.LayerNorm(mlp_dim)

        # RRT编码器（区域注意力）
        self.onliner_encoder = RRTEncoder(
            mlp_dim=mlp_dim, pos_pos=pos_pos, pos=pos, peg_k=peg_k,
            attn=attn, region_num=region_num, n_layers=n_layers,
            n_heads=n_heads, drop_path=drop_path, drop_out=trans_dropout,
            ffn=ffn, ffn_act=ffn_act, mlp_ratio=mlp_ratio,
            trans_dim=trans_dim, epeg=epeg, min_region_num=min_region_num,
            qkv_bias=qkv_bias, **kwargs
        )

        # VMamba编码器（替代MambaMIL）
        self.vmamba_encoder = VMambaEncoder(
            mlp_dim=mlp_dim,
            n_layers=vmamba_layers,
            d_state=d_state,
            drop_path=drop_path,
            drop_out=trans_dropout
        )

        # 特征聚合
        self.pool_fn = DAttention(mlp_dim, da_act, gated=da_gated, bias=da_bias,
                                  dropout=da_dropout) if pool == 'attn' else nn.AdaptiveAvgPool1d(1)

        # 分类头
        self.predictor = nn.Linear(mlp_dim, n_classes)

        self.apply(initialize_weights)

    def forward(self, x, label=None, return_attn=False, no_norm=False):
        """
        x: (B, N, input_dim) 或 (N, input_dim)
        label: 标签，训练时需要计算损失
        return_attn: 是否返回注意力权重
        no_norm: 是否跳过归一化

        返回:
            训练模式(label不为None): (Y_prob, Y_hat, loss) 或 (Y_prob, Y_hat, loss, attention)
            推理模式(label为None): logits 或 (logits, attention)
        """
        # 特征嵌入
        x = self.patch_to_emb(x)
        x = self.dp(x)

        # 如果是2D输入，添加batch维度
        if len(x.shape) == 2:
            x = x.unsqueeze(0)

        # RRT编码器(区域注意力)
        xr = self.onliner_encoder(x)
        x_shortcut = xr

        # VMamba编码器
        xcr = self.vmamba_encoder(xr)

        # 残差连接
        xcr = xcr + x_shortcut
        xcr = self.norm(xcr)

        # 特征聚合
        if return_attn:
            xcr, attn = self.pool_fn(xcr, return_attn=True, no_norm=no_norm)
        else:
            xcr = self.pool_fn(xcr)

        # 分类预测
        logits = self.predictor(xcr)

        # 训练模式：返回概率、预测和损失
        if label is not None:
            Y_prob = torch.softmax(logits, dim=1)
            Y_hat = torch.argmax(Y_prob, dim=1)

            # 确保label维度正确
            if len(label.shape) == 0:
                label = label.unsqueeze(0)

            # 计算损失
            loss_fn = torch.nn.CrossEntropyLoss()
            loss = loss_fn(logits, label)

            if return_attn:
                return Y_prob, Y_hat, loss, attn
            else:
                return Y_prob, Y_hat, loss

        # 推理模式：只返回logits
        else:
            if return_attn:
                return logits, attn
            else:
                return logits


if __name__ == "__main__":
    x = torch.rand(1, 100, 1024)

    # RRT+VMamba
    rrt_mil = RRTMIL(
        input_dim=1024,
        mlp_dim=512,
        n_classes=2,
        epeg_k=15,
        crmsa_k=3,
        vmamba_layers=1,  # VMamba层数
        d_state=16  # VMamba状态维度
    )

    logits = rrt_mil(x)  # (1, 2)
    print("Output shape:", logits.size())
