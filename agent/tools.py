"""Agent 工具集"""
from typing import Callable


class Tool:
    """一个工具：名字 + 描述 + 执行函数"""
    def __init__(self, name: str, description: str, func: Callable):
        self.name = name
        self.description = description
        self.func = func

    def __call__(self, input_str: str) -> str:
        return self.func(input_str)


class ToolRegistry:
    """工具注册表"""
    def __init__(self):
        self._tools = {}

    def register(self, tool: Tool):
        self._tools[tool.name] = tool

    def get(self, name: str):
        return self._tools.get(name)

    def describe(self) -> str:
        return "\n".join(f"  - {t.name}: {t.description}" for t in self._tools.values())


def create_default_tools(kb=None) -> ToolRegistry:
    """创建工具集。kb 是 KnowledgeBase 实例，传入后启用 retrieve 检索工具"""
    registry = ToolRegistry()

    # 计算器
    def calculator(expr: str) -> str:
        import re
        if not re.match(r'^[\d\s+\-*/%.()]+$', expr):
            return "错误：表达式包含不允许的字符"
        try:
            result = eval(expr, {"__builtins__": {}}, {})
            return str(result)
        except Exception as e:
            return f"计算错误: {e}"

    registry.register(Tool("calculator", "计算数学表达式，例如 2+3*4", calculator))

    # 当前时间
    from datetime import datetime
    registry.register(Tool(
        "current_time", "获取当前时间",
        lambda _: datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    # 知识库检索
    if kb is not None:
        registry.register(Tool(
            "retrieve",
            "检索本地知识库，找到与问题相关的文档片段（当问题涉及本地文档、用药说明、健康知识时使用）",
            kb.search,
        ))

    # 身体质量指数（BMI）
    def bmi(args: str) -> str:
        # 入参："身高cm,体重"，体重可带单位（斤/公斤/千克/kg），纯数字按 kg 处理
        try:
            parts = args.replace("，", ",").split(",")
            height_cm = float(parts[0].strip())
            w_raw = parts[1].strip()
            factor = 1.0
            for unit, f in (("公斤", 1.0), ("千克", 1.0), ("斤", 0.5), ("kg", 1.0), ("KG", 1.0)):
                if unit in w_raw:
                    factor = f
                    w_raw = w_raw.replace(unit, "")
                    break
            weight_kg = float(w_raw) * factor
            h = height_cm / 100
            val = weight_kg / (h * h)
            if val < 18.5:
                level = "偏瘦"
            elif val < 24:
                level = "正常"
            elif val < 28:
                level = "超重"
            else:
                level = "肥胖"
            return f"BMI={val:.1f}，按中国成人标准属于{level}范围"
        except Exception as e:
            return f"BMI 计算失败（入参格式：身高cm,体重，如 170,80）：{e}"

    registry.register(Tool(
        "bmi",
        "计算身体质量指数 BMI，入参为\"身高cm,体重\"（例如 170,80 表示 80kg）。体重写用户说的原数字和单位，如\"160,102斤\"，工具会自动把斤换算成千克",
        bmi,
    ))

    # 用药间隔
    def dose_interval(args: str) -> str:
        try:
            n = int(args.strip())
            if n <= 0:
                return "每天服药次数必须为正整数"
            interval = 24.0 / n
            return f"每天服药 {n} 次，建议服用间隔约 {interval:.1f} 小时"
        except Exception as e:
            return f"计算失败（入参应为每天服药次数，如 3）：{e}"

    registry.register(Tool(
        "dose_interval",
        "根据每天服药次数计算建议的服用间隔时间，入参为每天服药次数（例如 3）",
        dose_interval,
    ))

    return registry
