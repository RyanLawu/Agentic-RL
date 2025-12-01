#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
基于Qwen3和LangGraph的智能体主程序
负责智能体的正常使用和训练数据收集
"""

import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType
from langgraph.graph import StateGraph, END, START
from typing import List, Dict, Any
from datasets import Dataset
import json

# 导入自定义模块
from agent import Qwen3Agent
from utils import load_config
from data_collector import DataCollector, run_agent_for_data_collection


def main():
    """
    主函数：运行智能体并收集训练数据
    """
    # 加载配置
    config = load_config("config.json")
    
    # 初始化模型和tokenizer
    print("正在加载Qwen3模型...")
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    model = AutoModelForCausalLM.from_pretrained(
        config["model_name"],
        torch_dtype=torch.bfloat16 if config["use_bf16"] else torch.float16,
        device_map="auto"
    )
    
    # 应用LoRA配置
    print("应用LoRA配置...")
    lora_config = LoraConfig(
        r=config["lora_r"],  # LoRA秩
        lora_alpha=config["lora_alpha"],  # LoRA缩放因子
        target_modules=config["lora_target_modules"],  # 应用LoRA的目标模块
        lora_dropout=config["lora_dropout"],  # Dropout比率
        bias="none",  # 不对bias应用LoRA
        task_type=TaskType.CAUSAL_LM  # 任务类型为因果语言建模
    )
    
    # 获取PEFT模型
    model = get_peft_model(model, lora_config)
    print(f"可训练参数数量: {model.num_parameters_only_trainable}")
    
    # 创建智能体
    agent = Qwen3Agent(model=model, tokenizer=tokenizer, config=config)
    
    # 初始化LangGraph工作流
    workflow = StateGraph(agent.AgentState)
    
    # 添加节点
    workflow.add_node("planning", agent.planning_node)  # 规划节点
    workflow.add_node("tool_usage", agent.tool_usage_node)  # 工具使用节点
    workflow.add_node("memory", agent.memory_node)  # 记忆节点
    workflow.add_node("reasoning", agent.reasoning_node)  # 推理节点
    
    # 设置边连接
    workflow.add_edge(START, "planning")  # 开始->规划
    workflow.add_edge("planning", "tool_usage")  # 规划->工具使用
    workflow.add_edge("tool_usage", "memory")  # 工具使用->记忆
    workflow.add_edge("memory", "reasoning")  # 记忆->推理
    workflow.add_edge("reasoning", END)  # 推理->结束
    
    # 编译工作流
    app = workflow.compile()
    
    # 创建智能体
    agent = Qwen3Agent(model=model, tokenizer=tokenizer, config=config)
    
    # 初始化LangGraph工作流
    workflow = StateGraph(agent.AgentState)
    
    # 添加节点
    workflow.add_node("planning", agent.planning_node)  # 规划节点
    workflow.add_node("tool_usage", agent.tool_usage_node)  # 工具使用节点
    workflow.add_node("memory", agent.memory_node)  # 记忆节点
    workflow.add_node("reasoning", agent.reasoning_node)  # 推理节点
    
    # 设置边连接
    workflow.add_edge(START, "planning")  # 开始->规划
    workflow.add_edge("planning", "tool_usage")  # 规划->工具使用
    workflow.add_edge("tool_usage", "memory")  # 工具使用->记忆
    workflow.add_edge("memory", "reasoning")  # 记忆->推理
    workflow.add_edge("reasoning", END)  # 推理->结束
    
    # 编译工作流
    app = workflow.compile()
    
    # 准备任务数据用于收集训练数据
    tasks = [
        "计算12345乘以6789的结果",
        "写一篇关于人工智能发展的短文",
        "解释量子力学的基本原理",
        "分析全球变暖对极地冰川的影响",
        "介绍深度学习在医疗领域的应用"
    ]
    
    # 初始化数据收集器
    collector = DataCollector("./collected_data")
    
    # 运行智能体收集数据
    print("开始运行智能体收集训练数据...")
    data_file = run_agent_for_data_collection(agent, tasks, collector, app)
    
    print(f"数据收集完成，共收集 {len(collector.collected_data)} 条轨迹数据")
    print(f"数据已保存至: {data_file}")
    print("\n接下来可以使用以下命令进行强化学习训练:")
    print(f"python train_rl.py --config config.json --data {data_file}")


if __name__ == "__main__":
    main()