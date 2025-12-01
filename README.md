# Agentic RL System Based on Qwen3 with LangGraph

本项目实现了基于千问(Qwen3)和LangGraph的智能体(Agent)强化学习系统，采用LoRA和GRPO算法对智能体的规划、工具使用、记忆、推理等能力进行增强。

## 项目架构

### 核心组件

1. **Main (`main.py`)** - 系统入口，负责初始化模型、智能体和训练器
2. **Agent (`agent.py`)** - 基于Qwen3和LangGraph的智能体实现
3. **RL Trainer (`rl_trainer.py`)** - GRPO算法实现，用于强化学习训练
4. **Data Collector (`data_collector.py`)** - 训练数据收集模块
5. **Training Script (`train_rl.py`)** - 独立的强化学习训练脚本
6. **Tools (`tools.py`)** - 智能体可使用的工具集合
7. **Utils (`utils.py`)** - 工具函数模块
8. **Config (`config.json`)** - 系统配置文件

### 技术特点

- **Qwen3模型**: 使用阿里巴巴集团最新推出的千问大语言模型作为基础
- **LangGraph框架**: 利用LangGraph构建智能体的工作流程，支持复杂的状态管理和节点交互
- **LoRA微调**: 通过低秩适应(LoRA)技术高效地微调大型语言模型
- **GRPO算法**: 采用DeepSeek提出的组相对策略优化算法进行强化学习训练
- **解耦架构**: 智能体使用与强化学习训练完全分离，支持离线批量训练

## 系统工作流程

```mermaid
graph TD
    A[Start] --> B[Planning Node]
    B --> C[Tool Usage Node]
    C --> D[Memory Node]
    D --> E[Reasoning Node]
    E --> F[End]
```

1. **规划节点(Planning Node)**: 根据任务生成详细的执行步骤
2. **工具使用节点(Tool Usage Node)**: 根据计划执行相应工具调用
3. **记忆节点(Memory Node)**: 存储和管理执行过程中产生的信息
4. **推理节点(Reasoning Node)**: 综合所有信息生成最终答案

## GRPO算法简介

Group Relative Policy Optimization(GRPO)是由DeepSeek提出的一种简化版PPO算法，专门用于大型语言模型的强化学习训练。与传统PPO相比，GRPO在保持性能的同时简化了实现复杂度。

### GRPO核心公式

```
L(θ) = E[min(r(θ) * A, clip(r(θ), 1-ε, 1+ε) * A)]
```

其中:
- `r(θ)` 是策略比率
- `A` 是优势函数
- `ε` 是裁剪参数

### GRPO组策略机制

在本项目中，GRPO算法的"组"概念对应于单个任务的完整轨迹，而不是多个候选答案。每个任务轨迹作为一个组进行处理：

1. **组的构成**：每个任务的所有状态-动作序列构成一个组
2. **基线计算**：使用批次内所有轨迹的平均奖励作为基线
3. **优势计算**：将每个轨迹的奖励与基线比较得到相对优势
4. **策略更新**：根据相对优势更新策略参数

这种设计既符合GRPO算法的本质，又兼顾了计算效率和实际效果。

## LoRA技术说明

Low-Rank Adaptation (LoRA) 是一种参数高效的微调技术，它通过在预训练模型的权重矩阵中引入低秩分解来减少可训练参数的数量。

### 为什么在智能体运行时也应用LoRA

在数据收集阶段（智能体运行时）应用LoRA的原因：

1. **模型结构一致性**：确保数据收集和训练阶段使用相同结构的模型
2. **简化代码逻辑**：避免为不同阶段维护不同的模型加载逻辑
3. **为训练做准备**：确保收集的数据能够直接用于后续的LoRA微调
4. **统一架构设计**：在整个系统中保持一致的模型结构

需要注意的是，在数据收集阶段，LoRA参数并未进行训练更新，它们保持初始值不变。只有在训练阶段，LoRA参数才会被实际训练。

## 安装和使用

### 环境要求

- Python 3.10+
- PyTorch 2.0+
- CUDA 11.8+ (推荐，用于GPU加速)

### 安装依赖

```bash
pip install -r requirements.txt
```

### 配置说明

在`config.json`中配置系统参数：

- `model_name`: 模型名称，默认为"Qwen/Qwen3-8B"
- `use_bf16`: 是否使用bfloat16精度
- `lora_*`: LoRA相关参数
- `grpo_*`: GRPO算法相关参数

## 使用方法

### 1. 收集训练数据

智能体在正常使用过程中收集训练数据：

```bash
python main.py
```

这将运行智能体处理一系列任务，并将生成的训练数据保存为JSON文件。

### 2. 强化学习训练

使用收集的数据进行强化学习训练：

```bash
python train_rl.py --config config.json --data ./collected_data/rl_training_data_*.json
```

## 自定义扩展

### 添加新工具

在`tools.py`中继承`BaseTool`类并实现`run`方法：

```python
class NewTool(BaseTool):
    def __init__(self):
        super().__init__(
            name="new_tool",
            description="工具描述"
        )
    
    def run(self, **kwargs):
        # 实现工具功能
        pass

# 注册工具
AVAILABLE_TOOLS["new_tool"] = NewTool()
```

### 修改智能体行为

在`agent.py`中修改各节点的实现逻辑：

1. `planning_node`: 修改规划生成逻辑
2. `tool_usage_node`: 修改工具选择和调用逻辑
3. `memory_node`: 修改记忆管理逻辑
4. `reasoning_node`: 修改推理和答案生成逻辑

## 训练流程

1. **数据准备**: 智能体在日常使用中积累任务数据
2. **轨迹收集**: 使用当前模型执行任务，收集执行轨迹
3. **奖励计算**: 根据执行结果计算奖励值
4. **策略更新**: 使用GRPO算法更新策略参数

## 项目文档

- `USAGE_GUIDE.md` - 详细的使用指南
- `TRAINING_DATA_FORMAT.md` - 训练数据格式说明
- `DATA_FLOW.md` - 数据流说明
- `DIRECT_RL_LIMITATIONS.md` - 为什么不能直接使用保存数据进行强化学习的说明
- `GRPO_GROUP_POLICY.md` - GRPO组策略和候选答案机制说明

## 注意事项

1. 本系统需要大量计算资源，建议使用GPU进行训练
2. 根据具体任务调整超参数以获得最佳效果
3. 实际部署时需要考虑安全性和可靠性问题
4. 需要有效的模型访问权限（如Qwen3模型的DashScope API密钥）
5. 项目采用解耦架构，支持离线训练和灵活调度