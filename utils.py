#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
工具函数模块
"""

import json
import os
from typing import Dict, Any


def load_config(config_path: str) -> Dict[str, Any]:
    """
    加载配置文件
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        Dict: 配置字典
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    return config


def save_config(config: Dict[str, Any], config_path: str):
    """
    保存配置文件
    
    Args:
        config: 配置字典
        config_path: 配置文件路径
    """
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def format_trajectory_for_training(trajectory: Dict[str, Any]) -> Dict[str, Any]:
    """
    格式化轨迹数据用于训练
    
    Args:
        trajectory: 轨迹数据
        
    Returns:
        Dict: 格式化后的数据
    """
    # 提取状态、动作、奖励等信息
    formatted_data = {
        "states": [],
        "actions": [],
        "rewards": [],
        "dones": []
    }
    
    # 根据轨迹数据填充格式化数据
    # 这里是一个示例实现，实际应用中需要根据具体的数据结构进行调整
    
    return formatted_data