#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
数据收集器模块
负责在智能体正常使用过程中收集训练数据并保存为JSON文件
"""

import json
import os
from datetime import datetime
from typing import List, Dict, Any
from dataclasses import asdict


class DataCollector:
    """
    数据收集器
    负责在智能体正常使用过程中收集训练数据
    """
    
    def __init__(self, save_dir: str = "./collected_data"):
        """
        初始化数据收集器
        
        Args:
            save_dir: 数据保存目录
        """
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.collected_data = []
    
    def collect_trajectory(self, initial_state: Dict[str, Any], final_state: Dict[str, Any], 
                         task: str) -> Dict[str, Any]:
        """
        收集单条轨迹数据
        
        Args:
            initial_state: 初始状态（字典格式）
            final_state: 最终状态（字典格式）
            task: 原始任务
            
        Returns:
            Dict: 轨迹数据
        """
        trajectory = {
            "id": len(self.collected_data),
            "timestamp": datetime.now().isoformat(),
            "initial_state": {
                "task": initial_state.task
            },
            "final_state": {
                "task": final_state.task,
                "plan": final_state.plan,
                "memory": final_state.memory,
                "intermediate_results": final_state.intermediate_results,
                "final_answer": final_state.final_answer,
                "reward": final_state.reward,
                "state_history": final_state.state_history,
                "action_history": final_state.action_history,
                "immediate_rewards": final_state.immediate_rewards
            },
            "item": {
                "task": task
            }
        }
        
        self.collected_data.append(trajectory)
        return trajectory
    
    def save_data(self, filename: str = None) -> str:
        """
        保存收集到的数据
        
        Args:
            filename: 文件名，如果为None则自动生成
            
        Returns:
            str: 保存的文件路径
        """
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"rl_training_data_{timestamp}.json"
        
        filepath = os.path.join(self.save_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.collected_data, f, ensure_ascii=False, indent=2)
        
        print(f"数据已保存至: {filepath}")
        return filepath
    
    def load_data(self, filepath: str) -> List[Dict[str, Any]]:
        """
        加载已保存的数据
        
        Args:
            filepath: 数据文件路径
            
        Returns:
            List[Dict]: 加载的数据
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return data


def run_agent_for_data_collection(agent, tasks: List[str], 
                                collector: 'DataCollector') -> str:
    """
    运行智能体收集数据
    
    Args:
        agent: 智能体实例
        tasks: 任务列表
        collector: 数据收集器
        
    Returns:
        str: 保存的数据文件路径
    """
    from langgraph.graph import StateGraph, END, START
    
    # 初始化LangGraph工作流
    workflow = StateGraph(agent.AgentState)
    
    # 添加节点
    workflow.add_node("planning", agent.planning_node)
    workflow.add_node("tool_usage", agent.tool_usage_node)
    workflow.add_node("memory", agent.memory_node)
    workflow.add_node("reasoning", agent.reasoning_node)
    
    # 设置边连接
    workflow.add_edge(START, "planning")
    workflow.add_edge("planning", "tool_usage")
    workflow.add_edge("tool_usage", "memory")
    workflow.add_edge("memory", "reasoning")
    workflow.add_edge("reasoning", END)
    
    # 编译工作流
    app = workflow.compile()
    
    # 对每个任务运行智能体并收集数据
    for task in tasks:
        print(f"处理任务: {task}")
        
        # 初始化状态
        initial_state = agent.AgentState()
        initial_state.task = task
        
        # 执行推理获得轨迹
        try:
            final_state = app.invoke(initial_state)
            
            # 收集轨迹数据
            collector.collect_trajectory(initial_state, final_state, task)
            
            print(f"任务 '{task}' 处理完成")
            
        except Exception as e:
            print(f"处理任务 '{task}' 时出错: {e}")
            continue
    
    # 保存数据
    filepath = collector.save_data()
    return filepath