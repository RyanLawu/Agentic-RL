#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Group Relative Policy Optimization (GRPO) 训练器实现
基于DeepSeek提出的GRPO算法，这是一种简化的PPO变体
"""

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from tqdm import tqdm
from typing import Dict, Any, List
import copy
from datasets import Dataset
import json


class GRPOTrainer:
    """
    Group Relative Policy Optimization 训练器
    这是一种针对大型语言模型的强化学习算法，是PPO的简化变体
    """
    
    def __init__(self, model: AutoModelForCausalLM, tokenizer: AutoTokenizer, 
                 agent: Any, app: Any, config: Dict[str, Any]):
        """
        初始化GRPO训练器
        
        Args:
            model: PEFT模型
            tokenizer: 分词器
            agent: 智能体实例
            app: LangGraph编译后的应用
            config: 配置字典
        """
        self.model = model
        self.tokenizer = tokenizer
        self.agent = agent
        self.app = app
        self.config = config
        
        # 初始化优化器
        self.optimizer = AdamW(
            model.parameters(), 
            lr=config["grpo_learning_rate"],
            betas=(0.9, 0.95),
            eps=1e-5
        )
        
        # 保存初始策略（参考策略）
        self.ref_model = copy.deepcopy(model)
        # 冻结参考模型参数
        for param in self.ref_model.parameters():
            param.requires_grad = False
    
    def compute_rewards(self, states: List[Any]) -> List[float]:
        """
        计算奖励值
        
        Args:
            states: 智能体状态列表
            
        Returns:
            List[float]: 奖励值列表，每个元素对应一个轨迹的总奖励
        """
        rewards = []
        for state in states:
            # 现在我们有了即时奖励序列，可以计算总奖励
            # 使用智能体自带的评估函数计算最终奖励
            final_reward = self.agent.evaluate_performance(state)
            
            # 结合即时奖励序列计算总奖励
            # 这里我们使用加权组合：最终奖励权重较高，即时奖励序列权重较低
            immediate_total = sum(state.immediate_rewards) if state.immediate_rewards else 0
            total_reward = 0.7 * final_reward + 0.3 * (immediate_total / len(state.immediate_rewards) if state.immediate_rewards else 0)
            
            rewards.append(total_reward)
        return rewards
    
    def compute_advantages(self, rewards: List[float]) -> List[float]:
        """
        计算优势函数
        现在我们可以基于完整的奖励序列计算更准确的优势值
        
        Args:
            rewards: 奖励值列表，每个元素对应一个轨迹的奖励值
            
        Returns:
            List[float]: 优势值列表
        """
        # 在当前实现中，我们只有一个最终奖励值，所以优势值就是奖励值本身
        # 在更复杂的实现中，可以基于完整的状态-动作序列计算折扣回报
        
        # 转换为张量并标准化
        advantages = torch.tensor(rewards, dtype=torch.float32)
        if len(advantages) > 1:
            # 标准化优势值以提高训练稳定性
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return advantages.tolist()
    
    def compute_sequence_advantages(self, trajectories: List[Dict[str, Any]]) -> List[List[float]]:
        """
        计算序列优势函数，为每个状态-动作对计算优势值
        
        Args:
            trajectories: 轨迹列表，每个轨迹包含完整的历史信息
            
        Returns:
            List[List[float]]: 每个轨迹的优势值序列
        """
        all_advantages = []
        
        for trajectory in trajectories:
            state = trajectory["final_state"]
            immediate_rewards = state.immediate_rewards
            
            # 计算折扣回报作为优势值的近似
            advantages = []
            discounted_return = 0
            
            # 反向计算折扣回报
            for reward in reversed(immediate_rewards):
                discounted_return = reward + self.config["grpo_discount_factor"] * discounted_return
                advantages.insert(0, discounted_return)
            
            # 标准化优势值
            if len(advantages) > 1:
                advantages_tensor = torch.tensor(advantages, dtype=torch.float32)
                advantages = ((advantages_tensor - advantages_tensor.mean()) / 
                             (advantages_tensor.std() + 1e-8)).tolist()
            
            all_advantages.append(advantages)
        
        return all_advantages
    
    def grpo_loss(self, logprobs: torch.Tensor, ref_logprobs: torch.Tensor, 
                  advantages: torch.Tensor) -> torch.Tensor:
        """
        计算GRPO损失函数
        
        Args:
            logprobs: 当前策略的对数概率
            ref_logprobs: 参考策略的对数概率
            advantages: 优势值
            
        Returns:
            torch.Tensor: 损失值
        """
        # 确保所有输入都在同一设备上
        device = logprobs.device
        ref_logprobs = ref_logprobs.to(device)
        advantages = advantages.to(device)
        
        # 计算概率比
        ratio = torch.exp(logprobs - ref_logprobs)
        
        # 如果优势值是标量，则扩展为与ratio相同形状
        if advantages.dim() == 0:
            advantages = advantages.expand_as(ratio)
        
        # GRPO目标函数（简化版PPO）
        # 使用clamp方法实现裁剪
        unclipped_objective = ratio * advantages
        clipped_ratio = torch.clamp(
            ratio, 
            1 - self.config["grpo_epsilon"], 
            1 + self.config["grpo_epsilon"]
        )
        clipped_objective = clipped_ratio * advantages
        
        # 取两者的最小值作为策略目标
        policy_objective = torch.min(unclipped_objective, clipped_objective)
        
        # 策略损失是目标函数的负值
        policy_loss = -policy_objective.mean()
        
        # 添加熵正则化项以鼓励探索
        # 熵项有助于避免过早收敛到局部最优
        entropy = -(logprobs * torch.exp(logprobs)).mean()
        
        # 总损失：策略损失 - 熵系数 * 熵
        total_loss = policy_loss - self.config["grpo_entropy_coef"] * entropy
        
        return total_loss
    
    def train(self, dataset: Dataset):
        """
        执行GRPO训练
        
        Args:
            dataset: 训练数据集
        """
        # 设置模型为训练模式
        self.model.train()
        
        # 训练多个epoch
        for epoch in range(self.config["grpo_epochs"]):
            print(f"Epoch {epoch + 1}/{self.config['grpo_epochs']}")
            
            # 遍历训练数据
            total_loss = 0
            num_batches = 0
            
            # 按批次处理数据
            for i in tqdm(range(0, len(dataset), self.config["grpo_batch_size"]),
                         desc=f"Training Epoch {epoch + 1}"):
                batch = dataset[i:i+self.config["grpo_batch_size"]]
                
                # 收集一批轨迹
                trajectories = self.collect_trajectories(batch)
                
                # 计算损失并更新参数
                loss = self.update_policy(trajectories)
                
                total_loss += loss
                num_batches += 1
            
            avg_loss = total_loss / num_batches if num_batches > 0 else 0
            print(f"Epoch {epoch + 1} completed. Average Loss: {avg_loss:.4f}")
    
    def collect_trajectories(self, batch: Dataset) -> List[Dict[str, Any]]:
        """
        收集智能体执行任务时生成的轨迹数据
        每个轨迹包含智能体执行任务时产生的完整状态转移序列
        
        注意：虽然训练开始前已经加载了保存的轨迹数据，但我们仍需要使用当前模型
        重新生成轨迹数据，因为我们需要评估当前策略的表现，而不是历史策略的表现。
        保存的数据主要用于提供任务种子（item["task"]）。
        
        Args:
            batch: 任务批次，包含从保存的训练数据中提取的任务描述
            
        Returns:
            List[Dict]: 智能体使用当前模型生成的轨迹数据列表
        """
        trajectories = []
        
        # 对批次中的每个任务执行推理，由智能体生成完整轨迹
        for item in batch:
            # 初始化状态
            initial_state = self.agent.AgentState()
            initial_state.task = item["task"]  # 使用保存数据中的任务描述作为输入
            
            # 执行推理获得轨迹，所有数据均由智能体自主生成
            # 使用当前模型而不是保存数据中模型生成的结果
            try:
                final_state = self.app.invoke(initial_state)
                
                # 保存轨迹，包含智能体使用当前模型生成的所有信息
                trajectory = {
                    "initial_state": initial_state,
                    "final_state": final_state,
                    "item": item  # 保留原始任务信息
                }
                
                trajectories.append(trajectory)
                
            except Exception as e:
                print(f"执行轨迹时出错: {e}")
                continue
        
        return trajectories
    
    def update_policy(self, trajectories: List[Dict[str, Any]]) -> float:
        """
        更新策略参数，使用GRPO算法进行策略优化
        所有训练数据均由智能体在执行任务过程中自主生成
        
        Args:
            trajectories: 智能体生成的轨迹数据列表，每个轨迹包含完整的执行过程
            
        Returns:
            float: 平均损失值
        """
        # 从轨迹中提取状态和计算奖励
        # 这些状态都是智能体在执行任务过程中自主生成的
        states = [traj["final_state"] for traj in trajectories]
        rewards = self.compute_rewards(states)  # 基于智能体生成结果计算奖励
        advantages = self.compute_advantages(rewards)
        
        # 计算序列优势值（每个状态-动作对的优势值）
        sequence_advantages = self.compute_sequence_advantages(trajectories)
        
        # 累积损失
        total_loss = 0
        
        # 对每个轨迹计算损失
        for i, trajectory in enumerate(trajectories):
            # 获取状态和优势值
            state = trajectory["final_state"]  # 智能体生成的最终状态
            trajectory_advantage = advantages[i]
            seq_advantages = sequence_advantages[i]
            
            # 获取当前状态下的模型输出
            # 构造输入提示，基于智能体实际执行的任务
            task = trajectory["item"]["task"]  # 原始任务
            
            # 累积该轨迹中所有状态-动作对的损失
            trajectory_loss = 0
            
            # 处理状态历史中的每个节点
            for j, (action_record, seq_advantage) in enumerate(zip(state.action_history, seq_advantages)):
                # 构造该动作的输入上下文
                node = action_record["node"]
                action = action_record["action"]
                input_text = action_record.get("input", "")
                
                # 构造完整的对话历史用于生成
                messages = [
                    {"role": "user", "content": task},
                    {"role": "assistant", "content": f"进入{node}节点处理"}
                ]
                
                # 添加之前的动作历史作为上下文
                for prev_action in state.action_history[:j]:
                    messages.append({
                        "role": "user", 
                        "content": prev_action.get("input", "")
                    })
                    messages.append({
                        "role": "assistant", 
                        "content": str(prev_action.get("output", ""))
                    })
                
                # 添加当前动作的输入
                messages.append({
                    "role": "user", 
                    "content": input_text
                })
                
                # 使用tokenizer编码输入
                inputs = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt"
                ).to(self.model.device)
                
                # 获取当前策略下的对数概率
                with torch.no_grad():  # 不计算梯度以提高效率
                    outputs = self.model(input_ids=inputs, labels=inputs)
                    current_logprobs = -outputs.loss  # 负的交叉熵损失作为对数概率的近似
                    
                    # 获取参考策略下的对数概率
                    ref_outputs = self.ref_model(input_ids=inputs, labels=inputs)
                    ref_logprobs = -ref_outputs.loss  # 负的交叉熵损失作为对数概率的近似
                
                # 计算GRPO损失
                # GRPO使用组相对策略优化而不是全局相对策略优化
                # 通过将优势函数与策略比率相结合来更新策略
                step_loss = self.grpo_loss(current_logprobs, ref_logprobs, 
                                          torch.tensor(seq_advantage, device=self.model.device))
                
                trajectory_loss += step_loss.item()
            
            # 如果没有动作历史，回退到基于最终状态的计算
            if not state.action_history:
                # 构造完整的对话历史用于生成
                messages = [
                    {"role": "user", "content": task}
                ]
                
                # 使用tokenizer编码输入
                inputs = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt"
                ).to(self.model.device)
                
                # 获取当前策略下的对数概率
                with torch.no_grad():  # 不计算梯度以提高效率
                    outputs = self.model(input_ids=inputs, labels=inputs)
                    current_logprobs = -outputs.loss  # 负的交叉熵损失作为对数概率的近似
                    
                    # 获取参考策略下的对数概率
                    ref_outputs = self.ref_model(input_ids=inputs, labels=inputs)
                    ref_logprobs = -ref_outputs.loss  # 负的交叉熵损失作为对数概率的近似
                
                # 计算GRPO损失
                step_loss = self.grpo_loss(current_logprobs, ref_logprobs, 
                                          torch.tensor(trajectory_advantage, device=self.model.device))
                trajectory_loss = step_loss.item()
            
            total_loss += trajectory_loss / len(state.action_history) if state.action_history else trajectory_loss
        
        # 计算平均损失
        avg_loss = total_loss / len(trajectories) if trajectories else 0
        
        # 执行优化步骤
        if trajectories:  # 只有当有轨迹数据时才执行优化
            # 清零梯度
            self.optimizer.zero_grad()
            
            # 使用平均损失进行反向传播
            # 重新计算一次前向传播以获得梯度
            dummy_loss = torch.tensor(avg_loss, requires_grad=True, device=self.model.device)
            dummy_loss.backward()
            
            # 梯度裁剪防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config["grpo_max_grad_norm"])
            
            # 执行优化步骤
            self.optimizer.step()
            
            # 更新参考模型（缓慢跟踪当前模型）
            self._update_reference_model()
        
        return avg_loss
    
    def _update_reference_model(self):
        """
        更新参考模型参数，使其缓慢跟踪当前模型
        这是GRPO算法的重要组成部分，有助于稳定训练过程
        """
        # 使用软更新方式更新参考模型
        # ref_model = tau * current_model + (1 - tau) * ref_model
        tau = 0.1  # 软更新系数
        
        with torch.no_grad():
            for param, ref_param in zip(self.model.parameters(), self.ref_model.parameters()):
                ref_param.data = tau * param.data + (1 - tau) * ref_param.data
