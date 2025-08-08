_base_ = [
    '../_base_/models/upernet_transnext.py', '../_base_/datasets/hr_gldd.py',
    '../_base_/default_runtime.py', '../_base_/schedules/schedule_40k.py'
]
crop_size = (128, 128)
norm_cfg = dict(type='BN', requires_grad=True)
data_preprocessor = dict(
    size=crop_size,
    type='SegDataPreProcessor',
    mean=[0.107, 0.148, 0.138, 0.5],
    std=[0.064, 0.072, 0.081, 0.102])
embed_dims = 96
model = dict(
    data_preprocessor=data_preprocessor,
    backbone=dict(
        _delete_=True,
        type='transnext_tiny',
        pretrained=None,
        pretrain_size=128,
        img_size=128,
        is_extrapolation=False,
        in_chans=4
    ),
    decode_head=dict(
        in_channels=[72, 144, 288, 576],
        num_classes=2
    ),
    auxiliary_head=dict(
        in_channels=288,
        num_classes=2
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
            'norm': dict(decay_mult=0.)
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

train_cfg = dict(val_interval=500)
default_hooks = dict(
    logger=dict(interval=100),
    checkpoint=dict(max_keep_ckpts=3, save_best='mIoU'))
