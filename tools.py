#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
智能体可以使用的工具集合
"""

import math
import requests
from typing import Dict, Any, List


class BaseTool:
    """工具基类"""
    
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
    
    def run(self, **kwargs) -> Any:
        """执行工具"""
        raise NotImplementedError


class CalculatorTool(BaseTool):
    """计算器工具"""
    
    def __init__(self):
        super().__init__(
            name="calculator",
            description="执行基本数学运算，包括加减乘除、幂运算、三角函数等"
        )
    
    def run(self, expression: str) -> Dict[str, Any]:
        """
        执行数学表达式计算
        
        Args:
            expression: 数学表达式字符串
            
        Returns:
            Dict: 包含结果和状态的字典
        """
        try:
            # 安全地计算表达式
            allowed_names = {
                k: v for k, v in math.__dict__.items() if not k.startswith("__")
            }
            allowed_names.update({"abs": abs, "round": round})
            
            result = eval(expression, {"__builtins__": {}}, allowed_names)
            return {
                "status": "success",
                "result": result,
                "expression": expression
            }
        except Exception as e:
            return {
                "status": "error",
                "message": str(e),
                "expression": expression
            }


class WebSearchTool(BaseTool):
    """网络搜索工具"""
    
    def __init__(self):
        super().__init__(
            name="web_search",
            description="在网络上搜索信息"
        )
    
    def run(self, query: str, num_results: int = 5) -> Dict[str, Any]:
        """
        执行网络搜索
        
        Args:
            query: 搜索查询
            num_results: 返回结果数量
            
        Returns:
            Dict: 包含搜索结果的字典
        """
        # 注意：这只是一个示例实现
        # 实际应用中需要接入真实的搜索引擎API
        return {
            "status": "success",
            "query": query,
            "results": [
                f"这是关于'{query}'的搜索结果{i}" for i in range(1, num_results + 1)
            ]
        }


class TextAnalyzerTool(BaseTool):
    """文本分析工具"""
    
    def __init__(self):
        super().__init__(
            name="text_analyzer",
            description="分析文本的情感、关键词、长度等属性"
        )
    
    def run(self, text: str) -> Dict[str, Any]:
        """
        分析文本特征
        
        Args:
            text: 待分析的文本
            
        Returns:
            Dict: 包含文本分析结果的字典
        """
        words = text.split()
        return {
            "status": "success",
            "word_count": len(words),
            "char_count": len(text),
            "avg_word_length": sum(len(word) for word in words) / len(words) if words else 0,
            "uppercase_ratio": sum(1 for c in text if c.isupper()) / len(text) if text else 0
        }


# 注册所有可用工具
AVAILABLE_TOOLS = {
    "calculator": CalculatorTool(),
    "web_search": WebSearchTool(),
    "text_analyzer": TextAnalyzerTool()
}


def get_tool(name: str) -> BaseTool:
    """
    根据名称获取工具实例
    
    Args:
        name: 工具名称
        
    Returns:
        BaseTool: 工具实例
    """
    return AVAILABLE_TOOLS.get(name)


def list_tools() -> List[Dict[str, str]]:
    """
    列出所有可用工具
    
    Returns:
        List[Dict]: 工具列表，每个元素包含工具名称和描述
    """
    return [
        {"name": tool.name, "description": tool.description}
        for tool in AVAILABLE_TOOLS.values()
    ]