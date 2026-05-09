#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Drone Delivery DIY data class definitions.
智运无人机 DIY 数据类定义。
"""


import numpy as np
from common_python.utils.common_func import create_cls
from agent_diy.conf.conf import Config


# ObsData: feature vector + legal action mask
# 观测数据：feature 为特征向量，legal_action 为合法动作掩码
ObsData = create_cls(
    "ObsData",
    feature=None,
    legal_action=None,
)


ActData = create_cls(
    "ActData",
    action=None,
    d_action=None,
    prob=None,
    value=None,
)


# SampleData is used to transfer training samples between aisrv and learner.
# SampleData用于在aisrv和learner之间传递训练样本
SampleData = create_cls(
    "SampleData",
    obs=Config.DIM_OF_OBSERVATION,  # Observation dimension / 观测维度
    legal_action=Config.ACTION_NUM,  # Legal action dimension / 合法动作维度
    act=1,  # Action dimension / 动作维度
    reward=Config.VALUE_NUM,  # Reward / 奖励
    done=1,  # Whether terminated / 是否结束
    value=Config.VALUE_NUM,  # Value function / 价值函数
    next_value=Config.VALUE_NUM,  # Next value / 下一状态价值
    advantage=Config.VALUE_NUM,  # Advantage function / 优势函数
    prob=Config.ACTION_NUM,  # Action probability distribution dimension / 动作概率分布维度
    reward_sum=Config.VALUE_NUM,  # Reward sum / 奖励总和
)


def reward_shaping(frame_no, score, terminated, truncated, remain_info, _remain_info, obs, _obs):
    """Reward shaping function.

    奖励塑形函数。
    """
    # Basic reward shaping - can be customized
    # 基础奖励塑形 - 可自定义
    shaped_reward = 0.0

    # Example: additional reward for progress
    # 示例：为进度提供额外奖励
    if "reward" in remain_info:
        shaped_reward += remain_info["reward"][0] if isinstance(remain_info["reward"], list) else remain_info["reward"]

    # Example: penalty for timeout
    # 示例：超时惩罚
    if truncated:
        shaped_reward -= 0.5

    return shaped_reward


def sample_process(list_sample_data):
    """Sample post-processing: fill next_value and compute GAE advantage.

    填充 next_value 并用 GAE 计算 advantage / reward_sum。
    """
    if len(list_sample_data) == 0:
        return list_sample_data

    # Fill next_value: each step's next_value = next step's value
    # 填充 next_value：每步的 next_value = 下一步的 value
    for i in range(len(list_sample_data) - 1):
        list_sample_data[i].next_value = list_sample_data[i + 1].value

    # For the last sample, next_value = 0 (terminal state)
    # 最后一个样本的 next_value = 0（终止状态）
    if len(list_sample_data) > 0:
        list_sample_data[-1].next_value = np.zeros(Config.VALUE_NUM, dtype=np.float32)

    # Compute GAE advantage
    # 计算 GAE 优势
    _calc_gae(list_sample_data)
    return list_sample_data


def _calc_gae(list_sample_data):
    """Generalized Advantage Estimation (GAE).

    广义优势估计。
    """
    if len(list_sample_data) == 0:
        return

    gae = 0.0
    gamma = Config.GAMMA
    lamda = Config.LAMDA

    for sample in reversed(list_sample_data):
        delta = sample.reward - sample.value + gamma * sample.next_value
        gae = gae * gamma * lamda + delta
        sample.advantage = gae
        sample.reward_sum = gae + sample.value
