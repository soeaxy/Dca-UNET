import warnings
from collections import OrderedDict
from copy import deepcopy

import swattention  # noqa: F401,F403
import torch  # noqa: F401,F403
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from DCNv4 import DCNv4  # noqa: F401,F403
from mamba_ssm import Mamba as Mamba  # noqa: F401,F403
from mmcv.cnn import build_norm_layer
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


class sw_qkrpb_cuda(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, rpb, height, width, kernel_size):
        attn_weight = swattention.qk_rpb_forward(query, key, rpb, height, width, kernel_size, CUDA_NUM_THREADS)

        ctx.save_for_backward(query, key)
        ctx.height, ctx.width, ctx.kernel_size = height, width, kernel_size

        return attn_weight

    @staticmethod
    def backward(ctx, d_attn_weight):
        query, key = ctx.saved_tensors
        height, width, kernel_size = ctx.height, ctx.width, ctx.kernel_size

        d_query, d_key, d_rpb = swattention.qk_rpb_backward(d_attn_weight.contiguous(), query, key, height, width,
                                                            kernel_size, CUDA_NUM_THREADS)

        return d_query, d_key, d_rpb, None, None, None


class sw_av_cuda(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_weight, value, height, width, kernel_size):
        output = swattention.av_forward(attn_weight, value, height, width, kernel_size, CUDA_NUM_THREADS)

        ctx.save_for_backward(attn_weight, value)
        ctx.height, ctx.width, ctx.kernel_size = height, width, kernel_size

        return output

    @staticmethod
    def backward(ctx, d_output):
        attn_weight, value = ctx.saved_tensors
        height, width, kernel_size = ctx.height, ctx.width, ctx.kernel_size

        d_attn_weight, d_value = swattention.av_backward(d_output.contiguous(), attn_weight, value, height, width,
                                                         kernel_size, CUDA_NUM_THREADS)

        return d_attn_weight, d_value, None, None, None


class AggregatedAttention(nn.Module):
    def __init__(self, dim, input_resolution, num_heads=8, window_size=3, qkv_bias=True,
                 attn_drop=0., proj_drop=0., sr_ratio=1, is_extrapolation=False):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.sr_ratio = sr_ratio

        self.is_extrapolation = is_extrapolation

        if not is_extrapolation:
            # The estimated training resolution is used for bilinear interpolation of the generated relative position bias.
            self.trained_H, self.trained_W = input_resolution
            self.trained_len = self.trained_H * self.trained_W
            self.trained_pool_H, self.trained_pool_W = input_resolution[0] // self.sr_ratio, input_resolution[
                1] // self.sr_ratio
            self.trained_pool_len = self.trained_pool_H * self.trained_pool_W

        assert window_size % 2 == 1, "window size must be odd"
        self.window_size = window_size
        self.local_len = window_size ** 2

        self.temperature = nn.Parameter(
            torch.log((torch.ones(num_heads, 1, 1) / 0.24).exp() - 1))  # Initialize softplus(temperature) to 1/0.24.

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.query_embedding = nn.Parameter(
            nn.init.trunc_normal_(torch.empty(self.num_heads, 1, self.head_dim), mean=0, std=0.02))
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.sr = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0)
        self.norm = nn.LayerNorm(dim)
        self.act = nn.GELU()

        # mlp to generate continuous relative position bias
        self.cpb_fc1 = nn.Linear(2, 512, bias=True)
        self.cpb_act = nn.ReLU(inplace=True)
        self.cpb_fc2 = nn.Linear(512, num_heads, bias=True)

        # relative_bias_local:
        self.relative_pos_bias_local = nn.Parameter(
            nn.init.trunc_normal_(torch.empty(num_heads, self.local_len), mean=0,
                                  std=0.0004))

        # dynamic_local_bias:
        self.learnable_tokens = nn.Parameter(
            nn.init.trunc_normal_(torch.empty(num_heads, self.head_dim, self.local_len), mean=0, std=0.02))
        self.learnable_bias = nn.Parameter(torch.zeros(num_heads, 1, self.local_len))

    def forward(self, x, hw_shape, relative_pos_index, relative_coords_table, seq_length_scale):
        H, W = hw_shape
        B, N, C = x.shape
        pool_H, pool_W = H // self.sr_ratio, W // self.sr_ratio
        pool_len = pool_H * pool_W

        # Generate queries, normalize them with L2, add query embedding, and then magnify with sequence length scale and temperature.
        # Use softplus function ensuring that the temperature is not lower than 0.
        q_norm = F.normalize(self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3), dim=-1)
        q_norm_scaled = (q_norm + self.query_embedding) * F.softplus(self.temperature) * seq_length_scale

        # Generate unfolded keys and values and l2-normalize them
        k_local, v_local = self.kv(x).reshape(B, N, 2 * self.num_heads, self.head_dim).permute(0, 2, 1, 3).chunk(2,
                                                                                                                 dim=1)

        # Compute local similarity
        attn_local = sw_qkrpb_cuda.apply(q_norm_scaled.contiguous(), F.normalize(k_local, dim=-1).contiguous(),
                                         self.relative_pos_bias_local,
                                         H, W, self.window_size)

        # Generate pooled features
        x_ = x.permute(0, 2, 1).reshape(B, -1, H, W).contiguous()
        x_ = F.adaptive_avg_pool2d(self.act(self.sr(x_)), (pool_H, pool_W)).reshape(B, -1, pool_len).permute(0, 2, 1)
        x_ = self.norm(x_)

        # Generate pooled keys and values
        kv_pool = self.kv(x_).reshape(B, pool_len, 2 * self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k_pool, v_pool = kv_pool.chunk(2, dim=1)

        if self.is_extrapolation:
            ##Use MLP to generate continuous relative positional bias for pooled features.
            pool_bias = self.cpb_fc2(self.cpb_act(self.cpb_fc1(relative_coords_table))).transpose(0, 1)[:,
                        relative_pos_index.view(-1)].view(-1, N, pool_len)
        else:
            ##Use MLP to generate continuous relative positional bias for pooled features.
            pool_bias = self.cpb_fc2(self.cpb_act(self.cpb_fc1(relative_coords_table))).transpose(0, 1)[:,
                        relative_pos_index.view(-1)].view(-1, self.trained_len, self.trained_pool_len)

            # bilinear interpolation:
            pool_bias = pool_bias.reshape(-1, self.trained_len, self.trained_pool_H, self.trained_pool_W)
            pool_bias = F.interpolate(pool_bias, (pool_H, pool_W), mode='bilinear')
            pool_bias = pool_bias.reshape(-1, self.trained_len, pool_len).transpose(-1, -2).reshape(-1, pool_len,
                                                                                                    self.trained_H,
                                                                                                    self.trained_W)
            pool_bias = F.interpolate(pool_bias, (H, W), mode='bilinear').reshape(-1, pool_len, N).transpose(-1, -2)

        # Compute pooled similarity
        attn_pool = q_norm_scaled @ F.normalize(k_pool, dim=-1).transpose(-2, -1) + pool_bias

        # Concatenate local & pooled similarity matrices and calculate attention weights through the same Softmax
        attn = torch.cat([attn_local, attn_pool], dim=-1).softmax(dim=-1)
        attn = self.attn_drop(attn)

        # Split the attention weights and separately aggregate the values of local & pooled features
        attn_local, attn_pool = torch.split(attn, [self.local_len, pool_len], dim=-1)
        attn_local = (q_norm @ self.learnable_tokens) + self.learnable_bias + attn_local
        x_local = sw_av_cuda.apply(attn_local.type_as(v_local), v_local.contiguous(), H, W, self.window_size)
        x_pool = attn_pool @ v_pool
        x = (x_local + x_pool).transpose(1, 2).reshape(B, N, C)

        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class Attention(nn.Module):
    def __init__(self, dim, input_resolution, num_heads=8, qkv_bias=True, attn_drop=0.,
                 proj_drop=0., is_extrapolation=False):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.is_extrapolation = is_extrapolation

        if not is_extrapolation:
            # The estimated training resolution is used for bilinear interpolation of the generated relative position bias.
            self.trained_H, self.trained_W = input_resolution
            self.trained_len = self.trained_H * self.trained_W

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.temperature = nn.Parameter(
            torch.log((torch.ones(num_heads, 1, 1) / 0.24).exp() - 1))  # Initialize softplus(temperature) to 1/0.24.

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.query_embedding = nn.Parameter(
            nn.init.trunc_normal_(torch.empty(self.num_heads, 1, self.head_dim), mean=0, std=0.02))
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        # mlp to generate continuous relative position bias
        self.cpb_fc1 = nn.Linear(2, 512, bias=True)
        self.cpb_act = nn.ReLU(inplace=True)
        self.cpb_fc2 = nn.Linear(512, num_heads, bias=True)

    def forward(self, x, hw_shape, relative_pos_index, relative_coords_table, seq_length_scale):
        H, W = hw_shape
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, -1, 3 * self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        q, k, v = qkv.chunk(3, dim=1)

        if self.is_extrapolation:
            # Use MLP to generate continuous relative positional bias
            rel_bias = self.cpb_fc2(self.cpb_act(self.cpb_fc1(relative_coords_table))).transpose(0, 1)[:,
                       relative_pos_index.view(-1)].view(-1, N, N)
        else:
            # Use MLP to generate continuous relative positional bias
            rel_bias = self.cpb_fc2(self.cpb_act(self.cpb_fc1(relative_coords_table))).transpose(0, 1)[:,
                       relative_pos_index.view(-1)].view(-1, self.trained_len, self.trained_len)
            # bilinear interpolation:
            rel_bias = rel_bias.reshape(-1, self.trained_len, self.trained_H, self.trained_W)
            rel_bias = F.interpolate(rel_bias, (H, W), mode='bilinear')
            rel_bias = rel_bias.reshape(-1, self.trained_len, N).transpose(-1, -2).reshape(-1, N, self.trained_H,
                                                                                           self.trained_W)
            rel_bias = F.interpolate(rel_bias, (H, W), mode='bilinear').reshape(-1, N, N).transpose(-1, -2)

        attn = ((F.normalize(q, dim=-1) + self.query_embedding) * F.softplus(
            self.temperature) * seq_length_scale) @ F.normalize(k, dim=-1).transpose(-2, -1) + rel_bias
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


@torch.no_grad()
def get_relative_position_cpb(query_size, key_size, pretrain_size=None,
                              device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):
    pretrain_size = pretrain_size or query_size
    axis_qh = torch.arange(query_size[0], dtype=torch.float32, device=device)
    axis_kh = F.adaptive_avg_pool1d(axis_qh.unsqueeze(0), key_size[0]).squeeze(0)
    axis_qw = torch.arange(query_size[1], dtype=torch.float32, device=device)
    axis_kw = F.adaptive_avg_pool1d(axis_qw.unsqueeze(0), key_size[1]).squeeze(0)
    axis_kh, axis_kw = torch.meshgrid(axis_kh, axis_kw)
    axis_qh, axis_qw = torch.meshgrid(axis_qh, axis_qw)

    axis_kh = torch.reshape(axis_kh, [-1])
    axis_kw = torch.reshape(axis_kw, [-1])
    axis_qh = torch.reshape(axis_qh, [-1])
    axis_qw = torch.reshape(axis_qw, [-1])

    relative_h = (axis_qh[:, None] - axis_kh[None, :]) / (pretrain_size[0] - 1) * 8
    relative_w = (axis_qw[:, None] - axis_kw[None, :]) / (pretrain_size[1] - 1) * 8
    relative_hw = torch.stack([relative_h, relative_w], dim=-1).view(-1, 2)

    relative_coords_table, idx_map = torch.unique(relative_hw, return_inverse=True, dim=0)

    relative_coords_table = torch.sign(relative_coords_table) * torch.log2(
        torch.abs(relative_coords_table) + 1.0) / torch.log2(torch.tensor(8, dtype=torch.float32))

    return idx_map, relative_coords_table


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


class DcsBlock(BaseModule):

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

        # mamba
        # self.skip_scale = nn.Parameter(torch.ones(1))
        self.mamba = Mamba(
            # This module uses roughly 3 * expand * d_model^2 parameters
            d_model=embed_dims,  # Model dimension d_model
            d_conv=4,  # Local convolution width
            expand=2,  # Block expansion factor
        )
        self.drop1 = build_dropout(dict(type='DropPath', drop_prob=drop_path_rate))
        self.norm2 = build_norm_layer(norm_cfg, embed_dims)[1]
        # end mamba

        # dcnv4
        # if is_dcn:
        #     self.dcn = DCNv4(
        #         channels=embed_dims,
        #         group=group,
        #         offset_scale=offset_scale,
        #         dw_kernel_size=dw_kernel_size,
        #         output_bias=output_bias,
        #     )
        #     self.drop1 = build_dropout(dict(type='DropPath', drop_prob=drop_path_rate))
        #     self.norm2 = build_norm_layer(norm_cfg, embed_dims)[1]
        #     self.act1 = build_activation_layer(act_cfg)
        # end dcnv4

        # swattention
        # if is_attn:
        #     if not is_extrapolation:
        #         H, W = input_resolution
        #         self.relative_pos_index, self.relative_coords_table = get_relative_position_cpb(
        #             query_size=input_resolution,
        #             key_size=(
        #                 H // sr_ratio,
        #                 W // sr_ratio),
        #             pretrain_size=pretrain_size
        #         )
        #     if sr_ratio == 1:
        #         self.attn = Attention(
        #             embed_dims,
        #             input_resolution,
        #             num_heads=num_heads,
        #             qkv_bias=qkv_bias,
        #             attn_drop=attn_drop,
        #             proj_drop=drop_rate,
        #             is_extrapolation=is_extrapolation)
        #     else:
        #         self.attn = AggregatedAttention(
        #             embed_dims,
        #             input_resolution,
        #             window_size=window_size,
        #             num_heads=num_heads,
        #             qkv_bias=qkv_bias,
        #             attn_drop=attn_drop,
        #             proj_drop=drop_rate,
        #             sr_ratio=sr_ratio,
        #             is_extrapolation=is_extrapolation)
        #     self.drop2 = build_dropout(dict(type='DropPath', drop_prob=drop_path_rate))
        #     self.norm3 = build_norm_layer(norm_cfg, embed_dims)[1]
        #     self.act2 = build_activation_layer(act_cfg)
        # end swattention

        # self.ffn = FFN(
        #     embed_dims=embed_dims,
        #     feedforward_channels=feedforward_channels,
        #     num_fcs=2,
        #     ffn_drop=drop_rate,
        #     dropout_layer=dict(type='DropPath', drop_prob=drop_path_rate),
        #     act_cfg=act_cfg,
        #     add_identity=True,
        #     init_cfg=None)

    def forward(self, x, hw_shape):

        def _inner_forward(x):
            identity = x
            x = self.norm1(x)

            # mamba
            x_mamba = self.mamba(x)
            x_mamba = self.drop1(x_mamba)
            x = x_mamba + identity
            identity = x
            x = self.norm2(x)
            # end mamba

            # dcnv4
            # if self.is_dcn:
            #     x1 = self.dcn(x, hw_shape)
            #     x1 = self.drop1(x1)
            #     x = x1 + identity
            #     identity = x
            #     x = self.norm2(x)
            #     x = self.act1(x)
            # end dcnv4

            # swattention
            # if self.is_attn:
            #     with torch.no_grad():
            #         H, W = hw_shape
            #         if self.is_extrapolation:
            #             relative_pos_index, relative_coords_table = get_relative_position_cpb(
            #                 query_size=(int(H), int(W)),
            #                 key_size=(int(H // self.sr_ratio), int(W // self.sr_ratio)),
            #                 pretrain_size=self.pretrain_size,
            #                 device=x.device
            #             )
            #         else:
            #             relative_pos_index = self.relative_pos_index
            #             relative_coords_table = self.relative_coords_table
            #         seq_length_scale = torch.log(
            #             torch.as_tensor((H // self.sr_ratio) * (W // self.sr_ratio), device=x.device))
            #
            #     x2 = self.attn(x, hw_shape, relative_pos_index, relative_coords_table, seq_length_scale)
            #     x2 = self.drop2(x2)
            #     x = x2 + identity
            #     identity = x
            #     x = self.norm3(x)
            #     x = self.act2(x)
            # end swattention

            # x = self.ffn(x, identity=identity)

            return x

        if self.with_cp and x.requires_grad:
            x = cp.checkpoint(_inner_forward, x)
        else:
            x = _inner_forward(x)

        return x


class DcsBlockSequence_enc(BaseModule):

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
            block = DcsBlock(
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


class DcsBlockSequence_dec(BaseModule):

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
            block = DcsBlock(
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


@MODELS.register_module()
class MambaUNet(BaseModule):
    def __init__(self,
                 pretrain_img_size=224,
                 pa_index=(1, 2, 3),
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

        num_layers = len(depths)
        self.num_layers = num_layers
        self.use_abs_pos_embed = use_abs_pos_embed

        assert stride_patch == patch_size, 'Use non-overlapping patch embed.'
        self.patch_size = patch_size
        self.is_extrapolation = is_extrapolation
        self.is_finalseg = is_finalseg
        self.pa_index = pa_index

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

        # self.layers_pa = ModuleList()
        # for i in range(num_layers):
        #     self.layers_pa.append(nn.Sequential(
        #         nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
        #         nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
        #         nn.MaxPool2d(kernel_size=2),
        #         nn.MaxPool2d(kernel_size=2, ceil_mode=True)
        #     ))

        self.layers_enc = ModuleList()
        in_channels = embed_dims
        for i in range(num_layers):
            downsample = PatchMerging(
                in_channels=in_channels,
                out_channels=2 * in_channels,
                norm_cfg=norm_cfg if patch_norm else None,
                init_cfg=None)
            layer_enc = DcsBlockSequence_enc(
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
        # in_channels = embed_dims
        # for bi in range(4):
        #     layers_enc_branch = ModuleList()
        #     self.layers_enc.append(layers_enc_branch)
        # for i in range(num_layers):
        #     layer_in_channels = in_channels // 4
        #     layer_group = max(groups[i] // 4, 1)
        #     for bi in range(4):
        #         downsample = PatchMerging(
        #             in_channels=layer_in_channels,
        #             out_channels=2 * layer_in_channels,
        #             norm_cfg=norm_cfg if patch_norm else None,
        #             init_cfg=None)
        #         layer_enc = DcsBlockSequence_enc(
        #             # add
        #             attn_drop=attn_drop_rate,
        #             num_heads=num_heads[i],
        #             input_resolution=to_2tuple(img_size // patch_size // (2 ** i)),
        #             qkv_bias=qkv_bias,
        #             sr_ratio=sr_ratios[i],
        #             is_extrapolation=is_extrapolation,
        #             pretrain_size=(
        #                 pretrain_img_size[0] // patch_size // (2 ** i),
        #                 pretrain_img_size[1] // patch_size // (2 ** i)
        #             ),
        #             # normal
        #             embed_dims=layer_in_channels,
        #             group=layer_group,
        #             feedforward_channels=int(mlp_ratio * layer_in_channels),
        #             depth=depths[i],
        #             offset_scale=offset_scale,
        #             dw_kernel_size=dw_kernel_size,
        #             dcn_output_bias=dcn_output_bias,
        #             drop_rate=drop_rate,
        #             drop_path_rate=dpr[sum(depths[:i]):sum(depths[:i + 1])],
        #             downsample=downsample,
        #             act_cfg=act_cfg,
        #             norm_cfg=norm_cfg,
        #             with_cp=with_cp,
        #             init_cfg=None)
        #         self.layers_enc[bi].append(layer_enc)
        #     in_channels *= 2

        self.layer_neck = DcsBlockSequence_enc(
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
            layer_dec = DcsBlockSequence_dec(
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

    def forward_enc(self, x, hw_shape):
        outs_enc = []
        outs_shape_enc = []
        for stage in self.layers_enc:
            x, hw_shape, out, out_hw_shape = stage(x, hw_shape)
            outs_enc.append(out)
            outs_shape_enc.append(out_hw_shape)

        return x, hw_shape, outs_enc, outs_shape_enc

        # all_final_x = []
        # all_final_hw_shape = []
        # all_outs_enc = []
        # all_outs_shape_enc = []
        #
        # ori_hw_shape = hw_shape
        # for bi, x in enumerate(x):
        #     hw_shape = ori_hw_shape
        #     outs_enc = []
        #     outs_shape_enc = []
        #     for stage in self.layers_enc[bi]:
        #         x, hw_shape, out, out_hw_shape = stage(x, hw_shape)
        #         outs_enc.append(out)
        #         outs_shape_enc.append(out_hw_shape)
        #
        #     all_final_x.append(x)
        #     all_final_hw_shape.append(hw_shape)
        #     all_outs_enc.append(outs_enc)
        #     all_outs_shape_enc.append(outs_shape_enc)
        #
        # out_outs_enc = []
        # for li in range(len(all_outs_enc[0])):
        #     out_enc = torch.cat([item[li] for item in all_outs_enc], dim=2)
        #     out_outs_enc.append(out_enc)
        #
        # out_x = torch.cat(all_final_x, dim=2)
        # out_hw_shape = all_final_hw_shape[0]
        # out_outs_shape_enc = all_outs_shape_enc[0]
        #
        # return out_x, out_hw_shape, out_outs_enc, out_outs_shape_enc

    def forward_dec(self, x, hw_shape, outs_enc, outs_shape_enc):
        outs_dec = []
        outs_shape_dec = []
        for i, stage in enumerate(self.layers_dec):
            x, hw_shape, out, out_hw_shape = stage(x, hw_shape, outs_enc[-1 - i], outs_shape_enc[-1 - i])
            outs_dec.append(x)
            outs_shape_dec.append(hw_shape)
        return x, hw_shape, outs_dec, outs_shape_dec

    def forward(self, x):
        # x_pa = x[:, self.pa_index, :, :]
        x, hw_shape = self.patch_embed(x)

        if self.use_abs_pos_embed:
            x = x + self.absolute_pos_embed
        x = self.drop_after_pos(x)

        # x_list = torch.chunk(x, 4, dim=2)
        # x, hw_shape, outs_enc, outs_shape_enc = self.forward_enc(x_list, hw_shape)
        x, hw_shape, outs_enc, outs_shape_enc = self.forward_enc(x, hw_shape)
        # for item in outs_enc:
        #     print(item.shape)
        # print(outs_shape_enc)
        # exit()

        x, hw_shape, _1, _2 = self.layer_neck(x, hw_shape)
        x, hw_shape, outs_dec, outs_shape_dec = self.forward_dec(x, hw_shape, outs_enc, outs_shape_enc)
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
