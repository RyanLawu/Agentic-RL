#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
基于Qwen3和LangGraph的智能体实现
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Annotated, Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langgraph.graph.message import add_messages
import operator
from tools import get_tool, list_tools
import json


@dataclass
class AgentState:
    """
    智能体状态定义
    使用LangGraph的状态管理机制
    """
    messages: Annotated[List[Any], add_messages] = field(default_factory=list)
    plan: List[str] = field(default_factory=list)  # 执行计划
    memory: Dict[str, Any] = field(default_factory=dict)  # 记忆存储
    intermediate_results: List[Any] = field(default_factory=list)  # 中间结果
    final_answer: str = ""  # 最终答案
    task: str = ""  # 当前任务
    reward: float = 0.0  # 总奖励值
    # 添加完整的状态转移序列记录
    state_history: List[Dict[str, Any]] = field(default_factory=list)  # 状态历史
    action_history: List[Dict[str, Any]] = field(default_factory=list)  # 动作历史
    immediate_rewards: List[float] = field(default_factory=list)  # 即时奖励序列


class Qwen3Agent:
    """
    基于Qwen3和LangGraph的智能体实现
    """
    
    def __init__(self, model: AutoModelForCausalLM, tokenizer: AutoTokenizer, config: Dict[str, Any]):
        """
        初始化智能体
        
        Args:
            model: Qwen3模型
            tokenizer: 分词器
            config: 配置字典
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.AgentState = AgentState
    
    def planning_node(self, state: AgentState) -> Dict[str, Any]:
        """
        规划节点：根据任务生成执行计划
        
        Args:
            state: 当前状态
            
        Returns:
            Dict: 更新的状态
        """
        # 记录进入规划节点的状态
        state.state_history.append({
            "node": "planning",
            "entry_state": {
                "task": state.task,
                "current_plan": state.plan.copy(),
                "memory": state.memory.copy()
            }
        })
        
        # 构造提示词
        system_prompt = """你是一个优秀的AI助手，擅长制定解决问题的详细步骤计划。
请根据用户提供的任务，生成一个清晰、有序的执行步骤列表。
输出格式为JSON数组，例如：["步骤1", "步骤2", "步骤3"]"""
        
        user_prompt = f"任务：{state.task}\n请生成解决此任务的详细步骤计划："
        
        # 构造消息
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        # 编码输入
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(self.model.device)
        
        # 生成响应
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7,
                top_p=0.9
            )
        
        # 解码响应
        response = self.tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
        
        try:
            # 解析计划
            plan = json.loads(response)
        except json.JSONDecodeError:
            # 如果解析失败，则按行分割
            plan = [line.strip("- ").strip() for line in response.split("\n") if line.strip()]
        
        # 记录选择的动作和结果
        action_record = {
            "node": "planning",
            "action": "generate_plan",
            "input": user_prompt,
            "output": plan,
            "timestamp": torch.datetime.now().isoformat() if hasattr(torch, 'datetime') else None
        }
        state.action_history.append(action_record)
        
        # 计算即时奖励（规划质量奖励）
        immediate_reward = self._compute_planning_reward(plan, state.task)
        state.immediate_rewards.append(immediate_reward)
        
        return {"plan": plan}
    
    def tool_usage_node(self, state: AgentState) -> Dict[str, Any]:
        """
        工具使用节点：根据计划执行相应的工具调用
        
        Args:
            state: 当前状态
            
        Returns:
            Dict: 更新的状态
        """
        # 记录进入工具使用节点的状态
        state.state_history.append({
            "node": "tool_usage",
            "entry_state": {
                "task": state.task,
                "current_plan": state.plan.copy(),
                "memory": state.memory.copy()
            }
        })
        
        intermediate_results = []
        
        # 获取可用工具列表
        tools_info = list_tools()
        tools_description = "\n".join([f"- {tool['name']}: {tool['description']}" for tool in tools_info])
        
        for step in state.plan:
            # 构造提示词，决定是否需要使用工具
            system_prompt = f"""你是一个智能工具选择器，请根据当前步骤判断是否需要使用工具。
如果需要使用工具，请从以下工具中选择合适的工具并提供参数：
{tools_description}

输出格式为JSON对象，例如：
{{"tool": "calculator", "params": {{"expression": "2+2"}}}}
如果不需要使用工具，请返回：
{{"tool": "none"}}

只返回JSON对象，不要添加其他内容。"""
            
            user_prompt = f"当前步骤：{step}\n请判断是否需要使用工具："
            
            # 构造消息
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
            
            # 编码输入
            inputs = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt"
            ).to(self.model.device)
            
            # 生成响应
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_new_tokens=256,
                    do_sample=True,
                    temperature=0.1,  # 使用较低温度确保准确性
                    top_p=0.9
                )
            
            # 解码响应
            response = self.tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
            
            # 记录工具选择动作
            action_record = {
                "node": "tool_usage",
                "action": "select_tool",
                "input": user_prompt,
                "output": response,
                "step": step
            }
            state.action_history.append(action_record)
            
            try:
                # 解析工具调用
                tool_call = json.loads(response)
                
                if tool_call.get("tool") != "none":
                    # 执行工具调用
                    tool = get_tool(tool_call["tool"])
                    if tool:
                        result = tool.run(**tool_call.get("params", {}))
                        intermediate_results.append({
                            "step": step,
                            "tool": tool_call["tool"],
                            "params": tool_call.get("params", {}),
                            "result": result
                        })
                        
                        # 记录工具执行动作
                        execution_record = {
                            "node": "tool_usage",
                            "action": "execute_tool",
                            "tool": tool_call["tool"],
                            "params": tool_call.get("params", {}),
                            "result": result,
                            "step": step
                        }
                        state.action_history.append(execution_record)
                        
                        # 计算工具使用即时奖励
                        immediate_reward = self._compute_tool_usage_reward(result)
                        state.immediate_rewards.append(immediate_reward)
                    else:
                        intermediate_results.append({
                            "step": step,
                            "error": f"未找到工具: {tool_call['tool']}"
                        })
                        state.immediate_rewards.append(-0.1)  # 工具未找到的惩罚
                else:
                    # 不需要使用工具
                    intermediate_results.append({
                        "step": step,
                        "tool": "none",
                        "result": "无需使用工具"
                    })
                    state.immediate_rewards.append(0.0)  # 中性奖励
                    
            except json.JSONDecodeError:
                # 解析失败
                intermediate_results.append({
                    "step": step,
                    "error": f"无法解析工具调用: {response}"
                })
                state.immediate_rewards.append(-0.2)  # 解析失败的惩罚
        
        return {"intermediate_results": intermediate_results}
    
    def memory_node(self, state: AgentState) -> Dict[str, Any]:
        """
        记忆节点：管理和更新记忆信息
        
        Args:
            state: 当前状态
            
        Returns:
            Dict: 更新的状态
        """
        # 记录进入记忆节点的状态
        state.state_history.append({
            "node": "memory",
            "entry_state": {
                "task": state.task,
                "current_plan": state.plan.copy(),
                "intermediate_results": [r.copy() for r in state.intermediate_results]
            }
        })
        
        # 将中间结果存入记忆
        memory_updates = {}
        
        for result in state.intermediate_results:
            step = result.get("step", "")
            tool_result = result.get("result", {})
            
            # 如果工具执行成功，将其结果存入记忆
            if isinstance(tool_result, dict) and tool_result.get("status") == "success":
                memory_updates[step] = tool_result
        
        # 更新记忆
        new_memory = state.memory.copy()
        new_memory.update(memory_updates)
        
        # 记录记忆更新动作
        action_record = {
            "node": "memory",
            "action": "update_memory",
            "updates": memory_updates,
            "new_memory_state": new_memory.copy()
        }
        state.action_history.append(action_record)
        
        # 计算记忆使用即时奖励
        immediate_reward = self._compute_memory_reward(memory_updates, state.memory)
        state.immediate_rewards.append(immediate_reward)
        
        return {"memory": new_memory}
    
    def reasoning_node(self, state: AgentState) -> Dict[str, Any]:
        """
        推理节点：综合所有信息生成最终答案
        
        Args:
            state: 当前状态
            
        Returns:
            Dict: 更新的状态
        """
        # 记录进入推理节点的状态
        state.state_history.append({
            "node": "reasoning",
            "entry_state": {
                "task": state.task,
                "plan": state.plan.copy(),
                "memory": state.memory.copy(),
                "intermediate_results": [r.copy() for r in state.intermediate_results]
            }
        })
        
        # 构造提示词
        system_prompt = """你是一个强大的问题解答AI，请根据给定的任务、执行计划、中间结果和记忆信息，生成准确完整的答案。
请确保答案逻辑清晰、内容完整，并直接回应原始任务。"""
        
        # 组织上下文信息
        context = f"""任务：{state.task}

执行计划：
{chr(10).join([f"{i+1}. {step}" for i, step in enumerate(state.plan)])}

中间结果：
{chr(10).join([f"- {str(result)}" for result in state.intermediate_results])}

记忆信息：
{json.dumps(state.memory, ensure_ascii=False, indent=2)}"""
        
        user_prompt = f"请根据以上信息回答任务：{state.task}"
        
        # 构造消息
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": context + "\n\n" + user_prompt}
        ]
        
        # 编码输入
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(self.model.device)
        
        # 生成响应
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_new_tokens=1024,
                do_sample=True,
                temperature=0.7,
                top_p=0.9
            )
        
        # 解码响应
        response = self.tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
        
        # 记录推理动作
        action_record = {
            "node": "reasoning",
            "action": "generate_answer",
            "input": user_prompt,
            "output": response
        }
        state.action_history.append(action_record)
        
        # 计算推理即时奖励
        immediate_reward = self._compute_reasoning_reward(response, state.task)
        state.immediate_rewards.append(immediate_reward)
        
        return {"final_answer": response}
    
    def _compute_planning_reward(self, plan: List[str], task: str) -> float:
        """
        计算规划质量的即时奖励
        
        Args:
            plan: 生成的计划
            task: 原始任务
            
        Returns:
            float: 即时奖励值
        """
        reward = 0.0
        
        # 计划长度奖励
        if 2 <= len(plan) <= 10:  # 合理的计划长度
            reward += 0.3
        elif len(plan) > 10:  # 过长的计划
            reward -= 0.1
            
        # 计划步骤多样性奖励
        if len(set(plan)) == len(plan):  # 没有重复步骤
            reward += 0.2
            
        # 任务相关性奖励
        task_keywords = set(task.split())
        plan_text = " ".join(plan).lower()
        overlap = sum(1 for kw in task_keywords if kw.lower() in plan_text)
        reward += min(overlap * 0.1, 0.3)
        
        return max(min(reward, 1.0), -1.0)  # 归一化到[-1, 1]
    
    def _compute_tool_usage_reward(self, result: Dict[str, Any]) -> float:
        """
        计算工具使用质量的即时奖励
        
        Args:
            result: 工具执行结果
            
        Returns:
            float: 即时奖励值
        """
        if not isinstance(result, dict):
            return -0.2  # 格式错误的惩罚
            
        if result.get("status") == "success":
            return 0.5  # 成功执行的奖励
        elif result.get("status") == "error":
            return -0.3  # 执行错误的惩罚
        else:
            return 0.0  # 中性奖励
    
    def _compute_memory_reward(self, updates: Dict[str, Any], previous_memory: Dict[str, Any]) -> float:
        """
        计算记忆使用质量的即时奖励
        
        Args:
            updates: 记忆更新
            previous_memory: 更新前的记忆
            
        Returns:
            float: 即时奖励值
        """
        reward = 0.0
        
        # 有效更新奖励
        if updates:
            reward += 0.2 * len(updates)  # 每个有效更新给予奖励
            
        # 避免重复存储
        for key in updates:
            if key in previous_memory:
                reward -= 0.1  # 重复存储的惩罚
                
        return max(min(reward, 1.0), -1.0)  # 归一化到[-1, 1]
    
    def _compute_reasoning_reward(self, answer: str, task: str) -> float:
        """
        计算推理质量的即时奖励
        
        Args:
            answer: 生成的答案
            task: 原始任务
            
        Returns:
            float: 即时奖励值
        """
        reward = 0.0
        
        # 答案长度奖励
        if 50 <= len(answer) <= 1000:
            reward += 0.3
        elif len(answer) > 1000:
            reward += 0.1  # 过长但至少有内容
            
        # 逻辑结构奖励
        logical_indicators = ["首先", "然后", "接着", "最后", "综上所述"]
        logical_score = sum(0.1 for indicator in logical_indicators if indicator in answer)
        reward += min(logical_score, 0.3)
        
        # 任务相关性奖励
        task_keywords = set(task.split())
        answer_words = set(answer.split())
        overlap = len(task_keywords.intersection(answer_words))
        reward += min(overlap * 0.1, 0.4)
        
        return max(min(reward, 1.0), -1.0)  # 归一化到[-1, 1]
    
    def evaluate_performance(self, state: AgentState) -> float:
        """
        评估智能体性能，返回奖励值
        基于任务完成质量、计划合理性、工具使用效率等多个维度计算奖励
        
        Args:
            state: 最终状态
            
        Returns:
            float: 奖励值 (0-1之间的归一化值)
        """
        reward = 0.0
        max_reward = 10.0  # 设定最大奖励值，方便后续归一化
        
        # 1. 答案质量奖励 (最多4分)
        answer = state.final_answer
        
        # 基础完整性奖励 (1分)
        if len(answer) > 20:  # 至少有一定长度的答案
            reward += 1.0
            
        # 逻辑结构奖励 (1分)
        logical_indicators = ["首先", "然后", "接着", "最后", "综上所述", "因此", "所以"]
        logical_score = sum(1 for indicator in logical_indicators if indicator in answer)
        reward += min(logical_score * 0.2, 1.0)  # 最多1分
        
        # 关键信息覆盖奖励 (2分)
        # 根据任务类型确定关键信息
        task_lower = state.task.lower()
        key_info_score = 0.0
        
        if "计算" in task_lower or "数学" in task_lower:
            # 对于数学计算任务，检查是否包含数字和运算符
            if any(char.isdigit() for char in answer):
                key_info_score += 1.0
        elif "写" in task_lower or "文章" in task_lower or "作文" in task_lower:
            # 对于写作任务，检查文章结构
            if len(answer) > 100:  # 文章有一定长度
                key_info_score += 1.0
            # 检查段落结构
            if "\n\n" in answer or "。" in answer:
                key_info_score += 1.0
        else:
            # 对于一般任务，检查通用关键信息
            if len(answer) > 50:
                key_info_score += 1.0
            # 检查是否有明确的结论或答案
            conclusion_keywords = ["答案是", "结论是", "综上", "所以", "因此"]
            if any(keyword in answer for keyword in conclusion_keywords):
                key_info_score += 1.0
                
        reward += key_info_score

        # 2. 计划执行奖励 (最多2分)
        if state.plan:
            # 计划存在奖励
            reward += 0.5
            
            # 计划完成度奖励
            completed_steps = sum(1 for result in state.intermediate_results 
                                if isinstance(result, dict) and result.get("result"))
            plan_completion = completed_steps / len(state.plan) if state.plan else 0
            reward += 1.5 * plan_completion  # 最多1.5分

        # 3. 工具使用奖励 (最多2分)
        if state.intermediate_results:
            # 使用了工具的基础奖励
            reward += 0.5
            
            # 有效工具使用奖励
            successful_tools = sum(1 for result in state.intermediate_results
                                 if isinstance(result, dict) 
                                 and result.get("result", {}).get("status") == "success")
            tool_success_rate = successful_tools / len(state.intermediate_results) if state.intermediate_results else 0
            reward += 1.5 * tool_success_rate  # 最多1.5分

        # 4. 记忆利用奖励 (最多1分)
        if state.memory:
            # 有效使用记忆的奖励
            reward += min(len(state.memory) * 0.1, 1.0)
            
        # 5. 任务相关性奖励 (最多1分)
        # 检查最终答案与原始任务的相关性
        task_keywords = [word for word in state.task.split() if len(word) > 1]
        if task_keywords:
            relevance_score = sum(1 for keyword in task_keywords if keyword in answer)
            reward += min(relevance_score * 0.2, 1.0)
        
        # 归一化奖励值到0-1之间
        normalized_reward = reward / max_reward
        return min(max(normalized_reward, 0.0), 1.0)  # 确保在0-1范围内
