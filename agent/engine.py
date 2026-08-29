"""ReAct Agent 循环引擎：Think → Act → Observe → ... → Final Answer"""
import json
import requests

from schema import AgentConfig, AgentAction, AgentActionType, AgentStep, ToolResult
from tools import ToolRegistry


class AgentLoop:
    def __init__(self, config: AgentConfig, tools: ToolRegistry):
        self.config = config
        self.tools = tools
        self.steps = []
        self.grammar = self._load_grammar()

    def _load_grammar(self) -> str:
        with open(self.config.grammar_file, "r", encoding="utf-8") as f:
            return f.read()

    def _build_system_prompt(self) -> str:
        tools_desc = self.tools.describe()
        return (
            "你是一个运行在本地的健康信息助手，帮助用户了解用药常识、健康指标和疾病管理知识。"
            "所有回答都应基于本地知识库，仅作信息参考，不替代医生的诊断。\n\n"
            "可用工具：\n"
            f"{tools_desc}\n\n"
            "回答约定：\n"
            "- 涉及用药、健康知识或疾病管理的问题，一律先调用 retrieve 检索知识库，再基于检索结果作答；检索不到内容时，如实说明知识库未收录。\n"
            "- 按需选择工具：数学计算用 calculator，查询当前时间用 current_time，身体质量指数用 bmi，服药间隔用 dose_interval。\n"
            "- 每次只调用一个工具；与任何工具都无关的简单问题可直接作答。\n"
            "- 回答中引用工具返回的数字时要保持一致；问题若含多个子问题，逐一说明，不要遗漏。\n"
            "- 用户描述症状求助诊断或治疗时，不要下结论，建议其咨询医生。\n\n"
            "工具入参说明：\n"
            "- bmi：入参为\"身高cm,体重\"，体重保留用户原话的数字和单位（如\"160,102斤\"），由工具自行换算。\n"
            "- dose_interval：入参为每天服药次数。\n"
            "- current_time：无需入参。\n\n"
            "输出格式：调用工具时输出 {\"type\":\"tool_call\",\"tool\":\"工具名\",\"input\":\"参数\"}；直接回答时输出 {\"type\":\"final_answer\",\"content\":\"答案\"}。\n\n"
            "示例：\n"
            '用户问"二甲双胍的服用禁忌" → {"type":"tool_call","tool":"retrieve","input":"二甲双胍的服用禁忌"}\n'
            '用户问"我身高160体重102斤，算一下BMI" → {"type":"tool_call","tool":"bmi","input":"160,102斤"}\n'
            '用户问"每天吃3次药，怎么吃" → {"type":"tool_call","tool":"dose_interval","input":"3"}\n'
            '用户问"你好" → {"type":"final_answer","content":"你好！我是你的本地健康信息助手"}'
        )

    def think(self, messages: list) -> AgentAction:
        """调用模型决策下一步（Think 步骤）"""
        body = {
            "messages": messages,
            "grammar": self.grammar,
            "max_tokens": 256,
            "stream": False,
        }
        resp = requests.post(
            f"{self.config.server_url}/v1/chat/completions",
            json=body,
            timeout=self.config.timeout_sec,
        )
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        result = json.loads(content)

        if result.get("type") == "tool_call":
            return AgentAction(
                type=AgentActionType.TOOL_CALL,
                tool=result.get("tool"),
                input=result.get("input"),
            )
        return AgentAction(
            type=AgentActionType.FINAL_ANSWER,
            content=result.get("content"),
        )

    def act(self, action: AgentAction) -> ToolResult:
        """执行工具调用（Act 步骤）"""
        tool = self.tools.get(action.tool)
        if tool is None:
            return ToolResult(
                tool=action.tool, input=action.input,
                output=f"未知工具：{action.tool}", success=False,
            )
        try:
            output = tool(action.input)
            return ToolResult(tool=action.tool, input=action.input, output=output, success=True)
        except Exception as e:
            return ToolResult(
                tool=action.tool, input=action.input,
                output=f"工具执行出错：{e}", success=False,
            )

    def run(self, user_query: str) -> dict:
        """主循环：Think → Act → Observe → ... → Final Answer"""
        self.steps = []
        messages = [
            {"role": "system", "content": self._build_system_prompt()},
            {"role": "user", "content": user_query},
        ]

        for i in range(self.config.max_steps):
            action = self.think(messages)
            step = AgentStep(step_num=i + 1, action=action)
            print(f"[Step {i+1}] {action.type.value}")

            if action.type == AgentActionType.FINAL_ANSWER:
                self.steps.append(step)
                return {"answer": action.content, "steps": len(self.steps), "trace": self.steps}

            result = self.act(action)
            step.result = result
            self.steps.append(step)
            print(f"  -> {action.tool}({action.input}) = {result.output[:80]}")

            messages.append({
                "role": "assistant",
                "content": json.dumps(
                    {"type": "tool_call", "tool": action.tool, "input": action.input},
                    ensure_ascii=False,
                ),
            })
            messages.append({
                "role": "user",
                "content": f"工具 {action.tool} 返回结果：{result.output}\n请基于以上结果作答。",
            })

        return {
            "answer": "达到最大步数限制，请求终止",
            "steps": len(self.steps),
            "trace": self.steps,
            "exceeded_max_steps": True,
        }