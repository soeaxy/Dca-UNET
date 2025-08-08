_base_ = [
    '../_base_/models/upernet_swin.py', '../_base_/datasets/gdcld.py',
    '../_base_/default_runtime.py', '../_base_/schedules/schedule_40k.py'
]
crop_size = (512, 512)
norm_cfg = dict(type='BN', requires_grad=True)
data_preprocessor = dict(
    size=crop_size,
    type='SegDataPreProcessor',
    mean=[93.560, 102.697, 85.597],
    std=[54.856, 50.847, 45.781])
embed_dims = 64
model = dict(
    data_preprocessor=data_preprocessor,
    backbone=dict(
        _delete_=True,
        type='DcaUNet',
        embed_dims=embed_dims,
        drop_path_rate=0.3,
        is_dcn=True,
        is_attn=True,
        is_dcn_neck=True,
        is_attn_neck=True,
        is_extrapolation=False,
        img_size=512,
        in_channels=3,
        patch_size=4,
        stride_patch=4,
        depths=(2, 2, 2, 2),
        depths_neck=2,
        groups=(4, 8, 16, 32),
        groups_neck=32,
        sr_ratios=(8, 4, 2, 1),
        sr_ratios_neck=1,
        num_heads=(4, 4, 4, 4),
        num_heads_neck=4,
        is_finalseg=True,
        # attn_drop_rate=0.1,
    ),
    decode_head=dict(
        _delete_=True,
        type='NoneHead',
        in_channels=2,
        dropout_ratio=0.,
        channels=2,
        in_index=-1,
        num_classes=2,
        loss_decode=[
            dict(type='FocalLoss', class_weight=[0.1, 1], loss_weight=1.0)
        ]
    ),
    auxiliary_head=dict(
        type='FCNHead',
        num_classes=2,
        in_channels=embed_dims,
        in_index=-2,
        channels=256,
        dropout_ratio=0.1,
        num_convs=1,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=[
            dict(type='FocalLoss', class_weight=[0.1, 1], loss_weight=0.4)
        ]
    ),
    test_cfg=dict(mode='slide', crop_size=crop_size, stride=(256, 256))
)

# AdamW optimizer, no weight decay for position embedding & layer norm
# in backbone
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW', lr=0.00006, betas=(0.9, 0.999), weight_decay=0.01),
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'relative_position_bias_table': dict(decay_mult=0.),
            'norm': dict(decay_mult=0.),
        }))

train_cfg = dict(val_interval=4000)
default_hooks = dict(
    logger=dict(interval=100),
    checkpoint=dict(max_keep_ckpts=3, save_best='mIoU', interval=10 ** 5))
