"""Agent 运行时数据结构定义"""
import os
from dataclasses import dataclass
from enum import Enum
from typing import Optional

# 计算项目根目录（schema.py 在 agent/ 下，向上两级就是项目根）
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class AgentActionType(str, Enum):
    """模型的决策类型"""
    TOOL_CALL = "tool_call"
    FINAL_ANSWER = "final_answer"


@dataclass
class AgentAction:
    """模型的一次决策输出（对应 grammar 约束的两种格式之一）"""
    type: AgentActionType
    tool: Optional[str] = None
    input: Optional[str] = None
    content: Optional[str] = None


@dataclass
class ToolResult:
    """工具执行结果"""
    tool: str
    input: str
    output: str
    success: bool = True


@dataclass
class AgentStep:
    """Agent 循环中的一步"""
    step_num: int
    action: AgentAction
    result: Optional[ToolResult] = None


@dataclass
class AgentConfig:
    """Agent 配置"""
    server_url: str = "http://localhost:8080"
    max_steps: int = 10
    timeout_sec: int = 120
    grammar_file: str = os.path.join(_PROJECT_ROOT, "grammars", "agent-toolcall.gbnf")
