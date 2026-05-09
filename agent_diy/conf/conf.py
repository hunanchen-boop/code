#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Drone Delivery DIY configuration.
智运无人机 DIY 配置。
"""


import numpy as np


# Configuration, including dimension settings and algorithm parameter settings.
# 配置，包含维度设置，算法参数设置
class Config:

    # Whether to use CNN networks
    # 是否使用CNN网络
    USE_CNN = False
    VIEW_SIZE = 50 if USE_CNN else 0

    # Feature dimensions based on preprocessor (22D total)
    # 基于预处理器的特征维度（总共22维）
    HERO_STATE_DIM = 4
    STATION_DIM = 7 * 1  # 最近1个驿站
    LEGAL_ACT_DIM = 8
    INDICATOR_DIM = 3

    FEATURES = [
        HERO_STATE_DIM,
        STATION_DIM,
        LEGAL_ACT_DIM,
        INDICATOR_DIM,
    ]
    FEATURE_SPLIT_SHAPE = FEATURES
    FEATURE_LEN = sum(FEATURES)  # 22
    DIM_OF_OBSERVATION = FEATURE_LEN

    # For compatibility with existing code
    # 兼容现有代码
    FEATURE_VECTOR_SHAPE = (FEATURE_LEN,)
    FEATURE_IMAGE_SHAPE = (4, VIEW_SIZE + 1, VIEW_SIZE + 1)

    # Action space / 动作空间
    ACTION_NUM = 8
    ACTION_SHAPE = (ACTION_NUM,)
    LABEL_SIZE_LIST = [ACTION_NUM]
    LEGAL_ACTION_SIZE_LIST = LABEL_SIZE_LIST.copy()

    # Value head (single) / 价值头（单头）
    VALUE_NUM = 1
    VALUE_SHAPE = (VALUE_NUM,)

    # ========== 超参数优化（加速收敛）==========
    # 折扣因子，注重长期回报
    GAMMA = 0.995
    # GAE lambda，平衡偏差与方差
    LAMDA = 0.95

    # 初始学习率（从3e-4提高到5e-4加速收敛）
    START_LR = 5e-4

    # 价值函数损失系数
    VALUE_LOSS_COEFF = 0.5

    # 熵正则化系数（增加探索，避免陷入局部最优）
    ENTROPY_LOSS_COEFF = 0.01

    # PPO裁剪范围（略微放宽，允许更大策略更新）
    CLIP_PARAM = 0.25

    # 价值函数系数（兼容PPO常用命名）
    VF_COEF = 0.5

    # 梯度裁剪范围（稳定训练）
    GRAD_CLIP_RANGE = 0.5
    USE_GRAD_CLIP = True

    # 每次采样后的学习轮数（提高样本效率，需algorithm.py支持）
    # 如果算法类不支持请忽略，框架默认通常为10
    NUM_LEARN_EPOCHS = 15

    # 批量大小（增大稳定梯度估计）
    BATCH_SIZE = 512