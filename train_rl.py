#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
独立的强化学习训练脚本
负责加载智能体生成的数据集进行强化学习训练
"""

import torch
import json
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType
from typing import List, Dict, Any
import os

from agent import Qwen3Agent
from rl_trainer import GRPOTrainer
from utils import load_config
from data_collector import DataCollector


def load_training_data(data_path: str):
    """
    加载用于强化学习训练的数据
    
    Args:
        data_path: 数据文件路径
        
    Returns:
        List[Dict]: 训练数据，每个元素包含以下字段:
        {
            "id": 轨迹ID,
            "timestamp": 数据收集时间戳,
            "initial_state": {
                "task": 初始任务描述
            },
            "final_state": {
                "task": 任务描述,
                "plan": 执行计划列表,
                "memory": 记忆信息字典,
                "intermediate_results": 中间结果列表,
                "final_answer": 最终答案,
                "reward": 总体奖励值,
                "state_history": 状态历史列表,
                "action_history": 动作历史列表,
                "immediate_rewards": 即时奖励列表
            },
            "item": {
                "task": 原始任务
            }
        }
    """
    collector = DataCollector()
    data = collector.load_data(data_path)
    return data


def setup_model_and_tokenizer(config: Dict[str, Any]):
    """
    设置模型和分词器
    
    Args:
        config: 配置字典
        
    Returns:
        Tuple: (model, tokenizer)
    """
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
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        target_modules=config["lora_target_modules"],
        lora_dropout=config["lora_dropout"],
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )
    
    # 获取PEFT模型
    model = get_peft_model(model, lora_config)
    print(f"可训练参数数量: {model.num_parameters_only_trainable}")
    
    return model, tokenizer


def train_from_collected_data(config_path: str, data_path: str, output_dir: str = None):
    """
    基于收集的数据进行强化学习训练
    
    Args:
        config_path: 配置文件路径
        data_path: 训练数据路径
        output_dir: 输出目录
    """
    # 加载配置
    config = load_config(config_path)
    
    # 如果指定了输出目录，则更新配置
    if output_dir:
        config["output_dir"] = output_dir
    
    # 设置模型和分词器
    model, tokenizer = setup_model_and_tokenizer(config)
    
    # 创建智能体
    agent = Qwen3Agent(model=model, tokenizer=tokenizer, config=config)
    
    # 加载训练数据
    print(f"正在加载训练数据: {data_path}")
    training_data = load_training_data(data_path)
    print(f"加载了 {len(training_data)} 条训练数据")
    
    # 初始化LangGraph工作流（用于推理时的状态管理）
    from langgraph.graph import StateGraph, END, START
    
    workflow = StateGraph(agent.AgentState)
    workflow.add_node("planning", agent.planning_node)
    workflow.add_node("tool_usage", agent.tool_usage_node)
    workflow.add_node("memory", agent.memory_node)
    workflow.add_node("reasoning", agent.reasoning_node)
    workflow.add_edge(START, "planning")
    workflow.add_edge("planning", "tool_usage")
    workflow.add_edge("tool_usage", "memory")
    workflow.add_edge("memory", "reasoning")
    workflow.add_edge("reasoning", END)
    app = workflow.compile()
    
    # 初始化GRPO训练器
    trainer = GRPOTrainer(
        model=model,
        tokenizer=tokenizer,
        agent=agent,
        app=app,
        config=config
    )
    
    # 开始训练
    print("开始GRPO训练...")
    # 将数据转换为适合训练的格式
    from datasets import Dataset
    dataset = Dataset.from_list(training_data)
    
    trainer.train(dataset)
    
    print("训练完成!")
    
    # 保存模型
    if config.get("output_dir"):
        os.makedirs(config["output_dir"], exist_ok=True)
        model.save_pretrained(config["output_dir"])
        tokenizer.save_pretrained(config["output_dir"])
        print(f"模型已保存至: {config['output_dir']}")


def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description="基于收集数据的强化学习训练")
    parser.add_argument("--config", type=str, required=True, help="配置文件路径")
    parser.add_argument("--data", type=str, required=True, help="训练数据路径")
    parser.add_argument("--output", type=str, help="输出目录")
    
    args = parser.parse_args()
    
    train_from_collected_data(args.config, args.data, args.output)


if __name__ == "__main__":
    main()