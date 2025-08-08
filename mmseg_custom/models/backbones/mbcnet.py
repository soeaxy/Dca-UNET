import warnings
from collections import OrderedDict
from copy import deepcopy

import swattention  # noqa: F401,F403
import torch  # noqa: F401,F403
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from DCNv4 import DCNv4
from mmcv.cnn import build_norm_layer, build_activation_layer
from mmcv.cnn.bricks.transformer import build_dropout
from mmengine.logging import print_log
from mmengine.model import BaseModule, ModuleList
from mmengine.model.weight_init import (constant_init, trunc_normal_,
                                        trunc_normal_init)
from mmengine.runner import CheckpointLoader
from mmengine.utils import to_2tuple, to_4tuple
from mmseg.models.utils import PatchEmbed
from mmseg.models.utils.embed import PatchMerging
from mmseg.registry import MODELS

from .utils import *

CUDA_NUM_THREADS = 128


class PatchExpanding(BaseModule):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=2,
                 stride=None,
                 padding=0,
                 dilation=1,
                 bias=False,
                 norm_cfg=None,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)

        self.in_channels = in_channels
        self.out_channels = out_channels

        if stride is None:
            stride = kernel_size

        kernel_size = to_2tuple(kernel_size)
        stride = to_2tuple(stride)
        dilation = to_2tuple(dilation)
        padding = to_2tuple(padding)

        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.padding = padding

        sample_dim = in_channels // kernel_size[0] // kernel_size[1]
        self.norm = nn.LayerNorm(sample_dim) if norm_cfg else None
        self.expansion = nn.Linear(sample_dim, out_channels, bias=bias)

    @torch.no_grad()
    def calculate_fold_size(self, in_h, in_w, padding, dilation, kernel_size, stride):
        pad_h, pad_w = padding
        dil_h, dil_w = dilation
        k_h, k_w = kernel_size
        s_h, s_w = stride

        H = (in_h - 1) * s_h - 2 * pad_h + dil_h * (k_h - 1) + 1
        W = (in_w - 1) * s_w - 2 * pad_w + dil_w * (k_w - 1) + 1

        return int(H), int(W)

    def forward(self, x, hw_shape, desire_size):
        x_H, x_W = hw_shape

        fold_H, fold_W = self.calculate_fold_size(x_H, x_W, self.padding, self.dilation, self.kernel_size, self.stride)

        x = x.transpose(1, 2)  # B, L, C > B, C, L
        x = F.fold(x, (fold_H, fold_W), self.kernel_size, self.dilation, self.padding, self.stride)
        if x.shape[-2:] != desire_size:
            x = F.interpolate(input=x, size=desire_size, mode='bilinear', align_corners=True)
        B, C, s_H, s_W = x.shape
        x = x.view(B, C, -1)
        x = x.transpose(1, 2)  # B, C, L > B, L, C
        x = self.norm(x) if self.norm else x
        x = self.expansion(x)

        return x, desire_size


class FeatureFuse(BaseModule):
    def __init__(self,
                 channels,
                 gate_type='c',
                 branches=2,
                 drop_path_rate=0.,
                 reduction=4,
                 groups=4,
                 fusion_type='concat',
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        assert channels % groups == 0, "channels must be divisible by groups"

        self.channels = channels
        self.gate_type = gate_type
        self.groups = groups
        self.channels_per_group = channels // groups
        self.fusion_type = fusion_type

        # self.attn = nn.Sequential(
        #     nn.AdaptiveAvgPool2d(1),
        #     nn.Conv2d(channels, channels // reduction, 1),
        #     nn.ReLU(),
        #     nn.Conv2d(channels // reduction, channels * branches, 1),
        #     nn.Softmax(dim=1)
        # )

        # self.gate_attn = nn.Sequential(
        #     nn.Linear(channels, 2 * channels),
        #     nn.ReLU(),
        #     nn.Linear(2 * channels, channels),
        #     # nn.ReLU(),
        #     nn.Sigmoid()
        # )

        if fusion_type == 'concat':
            gate_input_dim = 2 * self.channels_per_group
        elif fusion_type == 'sum':
            gate_input_dim = self.channels_per_group
        else:
            raise ValueError(f"Unsupported fusion type: {fusion_type}")

        self.gate_attns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(gate_input_dim, gate_input_dim // reduction),
                build_norm_layer(dict(type='LN'), gate_input_dim // reduction)[1],
                nn.ReLU(),
                build_dropout(dict(type='DropPath', drop_prob=0.3)),
                nn.Linear(gate_input_dim // reduction, self.channels_per_group),
                nn.Sigmoid()
            ) for _ in range(groups)
        ])

    def forward(self, x, hw_shape, edge_feature):
        # B, L, C = x.shape
        # x_view = x.view(B, *hw_shape, C).permute(0, 3, 1, 2).contiguous()
        # fused = torch.stack((x_view, edge_feature), dim=1)  # [B,2,C,H,W]
        # attn = self.attn(torch.sum(fused, dim=1))  # [B,2*C,1,1]
        # attn = attn.view(B, self.branches, C, 1, 1)  # [B,2,C,1,1]
        # return (fused * attn).sum(dim=1).flatten(2).transpose(1, 2)  # [B,C,H,W] [B,L,C]

        x_groups = torch.split(x, self.channels_per_group, dim=2)  # 主特征分组
        edge_feature = edge_feature.expand(-1, self.channels_per_group, -1, -1).flatten(2).transpose(1, 2)
        outputs = []
        for i, x_part in enumerate(x_groups):

            if self.fusion_type == 'concat':
                fused = torch.cat([x_part, edge_feature], dim=2)  # [B, L, 2*(C/g)]
            elif self.fusion_type == 'sum':
                fused = x_part + edge_feature  # [B, L, C/g]
            outputs.append(x_part * self.gate_attns[i](fused))
        return torch.cat(outputs, dim=2)

        # B, L, C = x.shape
        # edge_feature = edge_feature.expand(-1, C, -1, -1)
        # gate = self.gate_attn(edge_feature.flatten(2).transpose(1, 2))
        # return x * gate


class DcaBlock(BaseModule):

    def __init__(self,
                 embed_dims,
                 group,
                 feedforward_channels,
                 num_heads,
                 input_resolution,
                 pretrain_size,
                 is_dcn=True,
                 is_attn=True,
                 attn_drop=0.,
                 qkv_bias=False,
                 sr_ratio=1,
                 is_extrapolation=False,
                 window_size=3,
                 offset_scale=1.0,
                 dw_kernel_size=None,
                 output_bias=False,
                 drop_rate=0.,
                 drop_path_rate=0.,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='LN'),
                 with_cp=False,
                 init_cfg=None):

        super().__init__(init_cfg=init_cfg)

        self.with_cp = with_cp
        self.sr_ratio = sr_ratio
        self.pretrain_size = pretrain_size
        self.is_extrapolation = is_extrapolation
        self.norm1 = build_norm_layer(norm_cfg, embed_dims)[1]
        self.is_dcn = is_dcn
        self.is_attn = is_attn

        # dcnv4
        if is_dcn:
            self.dcn = DCNv4(
                channels=embed_dims,
                group=group,
                offset_scale=offset_scale,
                dw_kernel_size=dw_kernel_size,
                output_bias=output_bias,
            )
            self.drop1 = build_dropout(dict(type='DropPath', drop_prob=drop_path_rate))
            self.norm2 = build_norm_layer(norm_cfg, embed_dims)[1]
            self.act1 = build_activation_layer(act_cfg)
        # end dcnv4

    def forward(self, x, hw_shape):

        def _inner_forward(x):
            identity = x
            x = self.norm1(x)

            # dcnv4
            if self.is_dcn:
                x1 = self.dcn(x, hw_shape)
                x1 = self.drop1(x1)
                x = x1 + identity
                identity = x
                x = self.norm2(x)
                x = self.act1(x)
            # end dcnv4

            return x

        if self.with_cp and x.requires_grad:
            x = cp.checkpoint(_inner_forward, x)
        else:
            x = _inner_forward(x)

        return x


class DcaBlockSequence_enc(BaseModule):

    def __init__(self,
                 embed_dims,
                 group,
                 feedforward_channels,
                 depth,
                 offset_scale=1.0,
                 dw_kernel_size=None,
                 dcn_output_bias=False,
                 drop_rate=0.,
                 drop_path_rate=0.,
                 downsample=None,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='LN'),
                 with_cp=False,
                 init_cfg=None,
                 **kwargs):
        super().__init__(init_cfg=init_cfg)

        if isinstance(drop_path_rate, list):
            drop_path_rates = drop_path_rate
            assert len(drop_path_rates) == depth
        else:
            drop_path_rates = [deepcopy(drop_path_rate) for _ in range(depth)]

        self.blocks = ModuleList()
        for i in range(depth):
            block = DcaBlock(
                embed_dims=embed_dims,
                group=group,
                feedforward_channels=feedforward_channels,
                offset_scale=offset_scale,
                dw_kernel_size=dw_kernel_size,
                output_bias=dcn_output_bias,
                drop_rate=drop_rate,
                drop_path_rate=drop_path_rates[i],
                act_cfg=act_cfg,
                norm_cfg=norm_cfg,
                with_cp=with_cp,
                init_cfg=None,
                **kwargs)
            self.blocks.append(block)

        self.downsample = downsample

    def forward(self, x, hw_shape):
        for block in self.blocks:
            x = block(x, hw_shape)

        if self.downsample:
            x_down, down_hw_shape = self.downsample(x, hw_shape)
            return x_down, down_hw_shape, x, hw_shape
        else:
            return x, hw_shape, x, hw_shape


class DcaBlockSequence_dec(BaseModule):

    def __init__(self,
                 embed_dims,
                 group,
                 feedforward_channels,
                 depth,
                 offset_scale=1.0,
                 dw_kernel_size=None,
                 dcn_output_bias=False,
                 drop_rate=0.,
                 drop_path_rate=0.,
                 upsample=None,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='LN'),
                 with_cp=False,
                 init_cfg=None,
                 **kwargs):
        super().__init__(init_cfg=init_cfg)

        if isinstance(drop_path_rate, list):
            drop_path_rates = drop_path_rate
            assert len(drop_path_rates) == depth
        else:
            drop_path_rates = [deepcopy(drop_path_rate) for _ in range(depth)]

        self.upsample = upsample

        self.cat_sample = nn.Linear(2 * embed_dims, embed_dims)

        self.blocks = ModuleList()
        for i in range(depth):
            block = DcaBlock(
                embed_dims=embed_dims,
                group=group,
                feedforward_channels=feedforward_channels,
                offset_scale=offset_scale,
                dw_kernel_size=dw_kernel_size,
                output_bias=dcn_output_bias,
                drop_rate=drop_rate,
                drop_path_rate=drop_path_rates[i],
                act_cfg=act_cfg,
                norm_cfg=norm_cfg,
                with_cp=with_cp,
                init_cfg=None,
                **kwargs)
            self.blocks.append(block)

    def forward(self, x, hw_shape, out_enc, out_shape_enc):

        if self.upsample:
            x_up, up_hw_shape = self.upsample(x, hw_shape, out_shape_enc)
            x_up = torch.cat([out_enc, x_up], dim=-1)
            x_up = self.cat_sample(x_up)
            for block in self.blocks:
                x_up = block(x_up, up_hw_shape)
            return x_up, up_hw_shape, x, hw_shape
        else:
            for block in self.blocks:
                x = block(x, hw_shape)
            return x, hw_shape, x, hw_shape


class BranchProcessing(BaseModule):
    """分支特征处理模块"""

    def __init__(self,
                 blur_times,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)

        self.blur_times = blur_times

        # 固定Sobel卷积核
        self.sobel_conv = nn.Conv2d(1, 2, kernel_size=3, padding=1, bias=False)
        sobel_kernel = torch.stack([
            torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32),  # x方向
            torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)  # y方向
        ])
        self.sobel_conv.weight.data = sobel_kernel.unsqueeze(1)
        self.sobel_conv.weight.requires_grad_(False)

    def forward(self, x):
        # 上采样模糊处理
        original_size = x.shape[2:]

        # 上采样到2倍分辨率
        x_up = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)

        # 多次平均池化模糊
        for _ in range(self.blur_times):
            x_up = F.avg_pool2d(x_up, kernel_size=3, stride=1, padding=1)

        # 下采样回原始尺寸
        x_down = F.interpolate(x_up, size=original_size, mode='bilinear', align_corners=False)

        # Sobel边缘检测
        edge = self.sobel_conv(x_down)
        edge = torch.sqrt(edge[:, 0] ** 2 + edge[:, 1] ** 2).unsqueeze(1)  # 合并梯度

        return edge


@MODELS.register_module()
class DcaUNet(BaseModule):
    def __init__(self,
                 # 新增分支参数
                 gate_type='c',
                 edge_indices=[0, 1, 2],  # 边界约束波段索引
                 blur_times=[2, 2, 2, 2],  # 每层的模糊次数
                 pretrain_img_size=224,
                 is_dcn=(True, True, False, False),
                 is_attn=(False, False, True, True),
                 is_dcn_neck=False,
                 is_attn_neck=True,
                 num_classes=2,
                 img_size=128,
                 sr_ratios=(4, 2, 1),
                 sr_ratios_neck=1,
                 qkv_bias=False,
                 is_extrapolation=False,
                 num_heads=(2, 4, 8),
                 num_heads_neck=16,
                 in_channels=14,
                 embed_dims=64,
                 patch_size=4,
                 mlp_ratio=4,
                 depths=(2, 2, 2),
                 depths_neck=2,
                 groups=(2, 4, 8),
                 groups_neck=16,
                 stride_patch=4,
                 offset_scale=0.5,
                 dw_kernel_size=None,
                 dcn_output_bias=False,
                 patch_norm=True,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.1,
                 use_abs_pos_embed=False,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='LN'),
                 with_cp=False,
                 pretrained=None,
                 frozen_stages=-1,
                 is_finalseg=False,
                 init_cfg=None):
        self.frozen_stages = frozen_stages

        if isinstance(pretrain_img_size, int):
            pretrain_img_size = to_2tuple(pretrain_img_size)
        elif isinstance(pretrain_img_size, tuple):
            if len(pretrain_img_size) == 1:
                pretrain_img_size = to_2tuple(pretrain_img_size[0])
            assert len(pretrain_img_size) == 2, \
                f'The size of image should have length 1 or 2, ' \
                f'but got {len(pretrain_img_size)}'

        assert not (init_cfg and pretrained), \
            'init_cfg and pretrained cannot be specified at the same time'
        if isinstance(pretrained, str):
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        elif pretrained is None:
            init_cfg = init_cfg
        else:
            raise TypeError('pretrained must be a str or None')

        if isinstance(is_dcn, bool):
            is_dcn = to_4tuple(is_dcn)
        if isinstance(is_attn, bool):
            is_attn = to_4tuple(is_attn)

        super().__init__(init_cfg=init_cfg)

        groups = (4, 4, 4, 4)
        groups_neck = 4

        num_layers = len(depths)
        self.num_layers = num_layers
        self.use_abs_pos_embed = use_abs_pos_embed
        # 新增分支网络相关参数
        self.edge_indices = edge_indices
        self.blur_times = blur_times
        self.gate_type = gate_type

        # set stochastic depth decay rule
        total_depth = sum(depths) + 1
        dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, total_depth)
        ]
        dpr_dec = list(reversed(dpr))
        depths_dec = list(reversed(depths))
        groups_dec = list(reversed(groups))
        num_heads_dec = list(reversed(num_heads))
        sr_ratios_dec = list(reversed(sr_ratios))
        is_dcn_dec = list(reversed(is_dcn))
        is_attn_dec = list(reversed(is_attn))

        # 1x1卷积降维到1通道
        self.branch_conv = nn.Conv2d(len(edge_indices), 1, kernel_size=1)

        # 每个编码器层对应的分支处理模块
        self.branch_process = nn.ModuleList()
        for bt in self.blur_times:
            self.branch_process.append(BranchProcessing(blur_times=bt))

        # 可学习的融合参数（每个编码器层一个）
        # self.alphas = nn.ParameterList([
        #     nn.Parameter(torch.tensor(0.1)) for _ in range(self.num_layers)
        # ])

        self.enc_edge_fuses = nn.ModuleList()
        self.dec_edge_fuses = nn.ModuleList()
        for i in range(num_layers):
            # 计算当前层输入通道数（根据下采样次数）
            if gate_type == 'c':
                in_ch = embed_dims * (2 ** i)
            elif gate_type == 'l':
                in_ch = (img_size // patch_size // (2 ** i)) ** 2
            else:
                raise TypeError('unkown gate_type')
            self.enc_edge_fuses.append(FeatureFuse(
                channels=in_ch,
                gate_type=gate_type,
                groups=4,
                drop_path_rate=dpr[sum(depths[:i + 1])]
            ))
            self.dec_edge_fuses.append(FeatureFuse(
                channels=in_ch,
                gate_type=gate_type,
                groups=4,
                drop_path_rate=dpr_dec[sum(depths_dec[:i])]
            ))

        assert stride_patch == patch_size, 'Use non-overlapping patch embed.'
        self.patch_size = patch_size
        self.is_extrapolation = is_extrapolation
        self.is_finalseg = is_finalseg

        self.patch_embed = PatchEmbed(
            in_channels=in_channels,
            embed_dims=embed_dims,
            conv_type='Conv2d',
            kernel_size=patch_size,
            stride=stride_patch,
            padding='corner',
            norm_cfg=norm_cfg if patch_norm else None,
            init_cfg=None)

        if self.use_abs_pos_embed:
            patch_row = pretrain_img_size[0] // patch_size
            patch_col = pretrain_img_size[1] // patch_size
            num_patches = patch_row * patch_col
            self.absolute_pos_embed = nn.Parameter(
                torch.zeros((1, num_patches, embed_dims)))

        self.drop_after_pos = nn.Dropout(p=drop_rate)

        self.layers_enc = ModuleList()
        in_channels = embed_dims
        for i in range(num_layers):
            downsample = PatchMerging(
                in_channels=in_channels,
                out_channels=2 * in_channels,
                norm_cfg=norm_cfg if patch_norm else None,
                init_cfg=None)
            layer_enc = DcaBlockSequence_enc(
                # add
                is_dcn=is_dcn[i],
                is_attn=is_attn[i],
                attn_drop=attn_drop_rate,
                num_heads=num_heads[i],
                input_resolution=to_2tuple(img_size // patch_size // (2 ** i)),
                qkv_bias=qkv_bias,
                sr_ratio=sr_ratios[i],
                is_extrapolation=is_extrapolation,
                pretrain_size=(
                    pretrain_img_size[0] // patch_size // (2 ** i),
                    pretrain_img_size[1] // patch_size // (2 ** i)
                ),
                # normal
                embed_dims=in_channels,
                group=groups[i],
                feedforward_channels=int(mlp_ratio * in_channels),
                depth=depths[i],
                offset_scale=offset_scale,
                dw_kernel_size=dw_kernel_size,
                dcn_output_bias=dcn_output_bias,
                drop_rate=drop_rate,
                drop_path_rate=dpr[sum(depths[:i]):sum(depths[:i + 1])],
                downsample=downsample,
                act_cfg=act_cfg,
                norm_cfg=norm_cfg,
                with_cp=with_cp,
                init_cfg=None)
            self.layers_enc.append(layer_enc)
            in_channels = downsample.out_channels

        self.layer_neck = DcaBlockSequence_enc(
            # add
            is_dcn=is_dcn_neck,
            is_attn=is_attn_neck,
            attn_drop=attn_drop_rate,
            num_heads=num_heads_neck,
            input_resolution=to_2tuple(img_size // patch_size // (2 ** num_layers)),
            qkv_bias=qkv_bias,
            sr_ratio=sr_ratios_neck,
            is_extrapolation=is_extrapolation,
            pretrain_size=(
                pretrain_img_size[0] // patch_size // (2 ** num_layers),
                pretrain_img_size[1] // patch_size // (2 ** num_layers)
            ),
            # normal
            embed_dims=in_channels,
            group=groups_neck,
            feedforward_channels=int(mlp_ratio * in_channels),
            depth=depths_neck,
            offset_scale=offset_scale,
            dw_kernel_size=dw_kernel_size,
            dcn_output_bias=dcn_output_bias,
            drop_rate=drop_rate,
            drop_path_rate=dpr[-1],
            act_cfg=act_cfg,
            norm_cfg=norm_cfg,
            with_cp=with_cp,
            init_cfg=None)

        self.layers_dec = ModuleList()
        for i in range(num_layers):
            upsample = PatchExpanding(
                in_channels=in_channels,
                out_channels=in_channels // 2,
                norm_cfg=norm_cfg if patch_norm else None,
                init_cfg=None)
            in_channels = upsample.out_channels
            layer_dec = DcaBlockSequence_dec(
                # add
                is_dcn=is_dcn_dec[i],
                is_attn=is_attn_dec[i],
                attn_drop=attn_drop_rate,
                num_heads=num_heads_dec[i],
                input_resolution=to_2tuple(img_size // patch_size // (2 ** (num_layers - i))),
                qkv_bias=qkv_bias,
                sr_ratio=sr_ratios_dec[i],
                is_extrapolation=is_extrapolation,
                pretrain_size=(
                    pretrain_img_size[0] // patch_size // (2 ** (num_layers - i)),
                    pretrain_img_size[1] // patch_size // (2 ** (num_layers - i))
                ),
                # normal
                embed_dims=in_channels,
                group=groups_dec[i],
                feedforward_channels=int(mlp_ratio * in_channels),
                depth=depths_dec[i],
                offset_scale=offset_scale,
                dw_kernel_size=dw_kernel_size,
                dcn_output_bias=dcn_output_bias,
                drop_rate=drop_rate,
                drop_path_rate=dpr_dec[sum(depths_dec[:i]):sum(depths_dec[:i + 1])],
                upsample=upsample,
                act_cfg=act_cfg,
                norm_cfg=norm_cfg,
                with_cp=with_cp,
                init_cfg=None)
            self.layers_dec.append(layer_dec)

        self.layer_final = PatchExpanding(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=patch_size,
            stride=None,
            norm_cfg=norm_cfg if patch_norm else None,
            init_cfg=None)

        if is_finalseg:
            self.finalseg = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def train(self, mode=True):
        """Convert the model into training mode while keep layers freezed."""
        super().train(mode)
        self._freeze_stages()

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            self.patch_embed.eval()
            for param in self.patch_embed.parameters():
                param.requires_grad = False
            if self.use_abs_pos_embed:
                self.absolute_pos_embed.requires_grad = False
            self.drop_after_pos.eval()

        for i in range(1, self.frozen_stages + 1):

            m = self.layers_enc[i - 1]
            m.eval()
            for param in m.parameters():
                param.requires_grad = False

    def init_weights(self):
        if self.init_cfg is None:
            print_log(f'No pre-trained weights for '
                      f'{self.__class__.__name__}, '
                      f'training start from scratch')
            if self.use_abs_pos_embed:
                trunc_normal_(self.absolute_pos_embed, std=0.02)
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    trunc_normal_init(m, std=.02, bias=0.)
                elif isinstance(m, nn.LayerNorm):
                    constant_init(m, val=1.0, bias=0.)
        else:
            assert 'checkpoint' in self.init_cfg, f'Only support ' \
                                                  f'specify `Pretrained` in ' \
                                                  f'`init_cfg` in ' \
                                                  f'{self.__class__.__name__} '
            ckpt = CheckpointLoader.load_checkpoint(
                self.init_cfg['checkpoint'], logger=None, map_location='cpu')
            if 'state_dict' in ckpt:
                _state_dict = ckpt['state_dict']
            elif 'model' in ckpt:
                _state_dict = ckpt['model']
            else:
                _state_dict = ckpt

            state_dict = OrderedDict()
            for k, v in _state_dict.items():
                if k.startswith('backbone.'):
                    state_dict[k[9:]] = v
                else:
                    state_dict[k] = v

            # strip prefix of state_dict
            if list(state_dict.keys())[0].startswith('module.'):
                state_dict = {k[7:]: v for k, v in state_dict.items()}

            # reshape absolute position embedding
            if state_dict.get('absolute_pos_embed') is not None:
                absolute_pos_embed = state_dict['absolute_pos_embed']
                N1, L, C1 = absolute_pos_embed.size()
                N2, C2, H, W = self.absolute_pos_embed.size()
                if N1 != N2 or C1 != C2 or L != H * W:
                    print_log('Error in loading absolute_pos_embed, pass')
                else:
                    state_dict['absolute_pos_embed'] = absolute_pos_embed.view(
                        N2, H, W, C2).permute(0, 3, 1, 2).contiguous()

            # interpolate position bias table if needed
            relative_position_bias_table_keys = [
                k for k in state_dict.keys()
                if 'relative_position_bias_table' in k
            ]
            for table_key in relative_position_bias_table_keys:
                table_pretrained = state_dict[table_key]
                if table_key in self.state_dict():
                    table_current = self.state_dict()[table_key]
                    L1, nH1 = table_pretrained.size()
                    L2, nH2 = table_current.size()
                    if nH1 != nH2:
                        print_log(f'Error in loading {table_key}, pass')
                    elif L1 != L2:
                        S1 = int(L1 ** 0.5)
                        S2 = int(L2 ** 0.5)
                        table_pretrained_resized = F.interpolate(
                            table_pretrained.permute(1, 0).reshape(
                                1, nH1, S1, S1),
                            size=(S2, S2),
                            mode='bicubic')
                        state_dict[table_key] = table_pretrained_resized.view(
                            nH2, L2).permute(1, 0).contiguous()

            # load state_dict
            self.load_state_dict(state_dict, strict=False)

    def forward_enc(self, x, hw_shape, branch_feat):
        outs_enc = []
        outs_shape_enc = []
        outs_edge = []
        for i, stage in enumerate(self.layers_enc):
            target_h, target_w = hw_shape
            branch_feat = F.interpolate(
                branch_feat,
                size=(target_h, target_w),
                mode='bilinear',
                align_corners=False
            )  # [B, 1, H_layer, W_layer]
            with torch.no_grad():  # 分支处理不需要梯度
                edge_feat = self.branch_process[i](branch_feat)  # [B, 1, h, w]
                outs_edge.append(edge_feat)

            x = self.enc_edge_fuses[i](x, hw_shape, edge_feat)

            x, hw_shape, out, out_hw_shape = stage(x, hw_shape)
            outs_enc.append(out)
            outs_shape_enc.append(out_hw_shape)

        return x, hw_shape, outs_enc, outs_shape_enc, outs_edge

    def forward_dec(self, x, hw_shape, outs_enc, outs_shape_enc, outs_edge):
        outs_dec = []
        outs_shape_dec = []
        for i, stage in enumerate(self.layers_dec):
            x, hw_shape, out, out_hw_shape = stage(x, hw_shape, outs_enc[-1 - i], outs_shape_enc[-1 - i])
            x = self.dec_edge_fuses[-1 - i](x, hw_shape, outs_edge[-1 - i])
            outs_dec.append(x)
            outs_shape_dec.append(hw_shape)
        return x, hw_shape, outs_dec, outs_shape_dec

    def forward(self, x):
        # 提取边界特征并降维
        edge = x[:, self.edge_indices, :, :]
        branch_feat = self.branch_conv(edge)

        x, hw_shape = self.patch_embed(x)

        if self.use_abs_pos_embed:
            x = x + self.absolute_pos_embed
        x = self.drop_after_pos(x)

        x, hw_shape, outs_enc, outs_shape_enc, outs_edge = self.forward_enc(x, hw_shape, branch_feat)

        x, hw_shape, _1, _2 = self.layer_neck(x, hw_shape)
        x, hw_shape, outs_dec, outs_shape_dec = self.forward_dec(x, hw_shape, outs_enc, outs_shape_enc, outs_edge)
        H, W = hw_shape
        x, hw_shape = self.layer_final(x, hw_shape, (H * self.patch_size, W * self.patch_size))

        outs = []
        outs_shape = []
        for i, item in enumerate(outs_dec):
            B, L, C = item.shape
            outs.append(item.view(B, *outs_shape_dec[i], C).permute(0, 3, 1, 2).contiguous())
            outs_shape.append(outs_shape_dec[i])
        B, L, C = x.shape
        x_dec = x.view(B, *hw_shape, C).permute(0, 3, 1, 2).contiguous()
        outs.append(x_dec)
        outs_shape.append(hw_shape)
        if self.is_finalseg:
            x_final = self.finalseg(x_dec)
            outs.append(x_final)

        return outs
