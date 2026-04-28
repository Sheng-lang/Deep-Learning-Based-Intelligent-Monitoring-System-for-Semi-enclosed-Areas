# -*- coding: utf-8 -*-
"""
ST-GCN 配置文件
用于NTU-RGB+D数据集的骨架行为识别
"""

model = dict(
    type='RecognizerGCN',
    backbone=dict(
        type='STGCN',
        in_channels=3,
        num_person=1,
        graph_cfg=dict(
            type='STGCNGraph',
            layout='ntu-rgb+d',
            strategy='spatial',
            max_hop=2,
        ),
        channel_wise=True,
        spatial_attention=True,
        temporal_attention=True,
        dropout=0.5,
    ),
    data_preprocessor=dict(
        type='ActionDataPreprocessor',
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
        format='NCTHW',
    ),
    cls_head=dict(
        type='GCNHead',
        in_channels=256,
        num_classes=60,
        dropout=0.5,
    ),
    # 训练配置
    train_cfg=dict(dropout=0.5),
    test_cfg=dict(average_clips='prob')
)

# 数据集配置
dataset_type = 'PoseDataset'
data_root = 'data/ntu60/annotations/'
ann_file_train = 'data/ntu60/xsub_train.pkl'
ann_file_val = 'data/ntu60/xsub_val.pkl'

# 训练参数
train_pipeline = [
    dict(type='Resize', scale=(256, 256)),
    dict(type='RandomScale', scale_range=(0.9, 1.1)),
    dict(type='RandomRotate', rotate_range=(-10, 10)),
    dict(type='RandomCrop', crop_size=256),
    dict(type='RandomFlip', flip_ratio=0.5, direction='horizontal'),
    dict(type='GeneratePoseTarget',
         sigma=0.6,
         use_score=True,
         with_kp=True,
         with_limb=False),
    dict(type='FormatPoseShape', format='NCTHW'),
    dict(type='PackActionInputs')
]

test_pipeline = [
    dict(type='Resize', scale=(256, 256)),
    dict(type='GeneratePoseTarget',
         sigma=0.6,
         use_score=True,
         with_kp=True,
         with_limb=False),
    dict(type='FormatPoseShape', format='NCTHW'),
    dict(type='PackActionInputs')
]

train_dataloader = dict(
    batch_size=16,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        ann_file=ann_file_train,
        data_root=data_root,
        pipeline=train_pipeline,
        split='xsub_train'
    )
)

val_dataloader = dict(
    batch_size=16,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        ann_file=ann_file_val,
        data_root=data_root,
        pipeline=test_pipeline,
        split='xsub_val'
    )
)

test_dataloader = val_dataloader

# 优化器
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='SGD', lr=0.1, momentum=0.9, weight_decay=0.0001, nesterov=True)
)

# 学习率调度
param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=80,
        by_epoch=True,
        milestones=[30, 60],
        gamma=0.1
    )
]

# 训练配置
train_cfg = dict(by_epoch=True, max_epochs=80, val_interval=5)

# 验证配置
val_cfg = dict()
test_cfg = dict()

# 默认钩子
default_hooks = dict(
    logger=dict(type='LoggerHook', interval=20),
    checkpoint=dict(
        type='CheckpointHook',
        save_best='auto',
        interval=5,
        max_keep_ckpts=3
    ),
    visualizer=dict(type='VisualizerHook'),
)
