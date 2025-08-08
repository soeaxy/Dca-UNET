_base_ = [
    '../_base_/models/upernet_swin.py', '../_base_/datasets/bijie.py',
    '../_base_/default_runtime.py', '../_base_/schedules/schedule_40k.py'
]
crop_size = (128, 128)
norm_cfg = dict(type='BN', requires_grad=True)
data_preprocessor = dict(
    size=crop_size,
    type='SegDataPreProcessor',
    mean=[0.303, 0.369, 0.31, 0.456],
    std=[0.142, 0.122, 0.105, 0.24])
embed_dims = 64
model = dict(
    data_preprocessor=data_preprocessor,
    backbone=dict(
        _delete_=True,
        type='DcsUNet',
        embed_dims=embed_dims,
        drop_path_rate=0.3,
        is_dcn=True,
        is_attn=True,
        is_dcn_neck=True,
        is_attn_neck=True,
        is_extrapolation=False,
        img_size=128,
        in_channels=4,
        patch_size=2,
        stride_patch=2,
        depths=(2, 2, 2, 2),
        depths_neck=2,
        groups=(4, 8, 16, 32),
        groups_neck=32,
        sr_ratios=(8, 4, 2, 1),
        sr_ratios_neck=1,
        num_heads=(4, 8, 16, 32),
        num_heads_neck=32,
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
            dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)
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
            dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.4)
        ]
    )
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

param_scheduler = [
    dict(
        type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=1500),
    dict(
        type='PolyLR',
        eta_min=0.0,
        power=1.0,
        begin=1500,
        end=40000,
        by_epoch=False,
    )
]

train_dataloader = dict(batch_size=4)
val_dataloader = dict(batch_size=1)
test_dataloader = val_dataloader

train_cfg = dict(val_interval=500)
default_hooks = dict(
    logger=dict(interval=100),
    checkpoint=dict(max_keep_ckpts=3, save_best='mIoU', interval=10 ** 5))
