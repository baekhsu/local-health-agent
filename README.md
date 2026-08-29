# 本地医疗健康助手（Local Health RAG Agent）

基于 [llama.cpp](https://github.com/ggml-org/llama.cpp) 的**本地私有化**医疗健康问答 Agent，采用 **ReAct 循环 + RAG 检索 + 工具调用**架构。模型推理、文档向量化、知识库全部在本地完成，健康数据不出本机。

> 免责声明：本项目为工程学习与演示用途，输出内容仅为健康信息参考，不构成医疗建议，请遵医嘱。

## 功能特性

- **全本地推理**：基于 llama.cpp 本地运行 LLM 与 Embedding，隐私数据不出本机
- **ReAct Agent 循环**：Think → Act → Observe 自主决策，多工具动态调用
- **RAG 检索增强**：12 篇医疗健康知识库，语义检索 + 向量库缓存
- **GBNF 语法约束**：在采样阶段锁定输出格式，工具调用 / 最终回答 100% 合法 JSON
- **垂直领域工具**：BMI 计算、服药间隔计算、计算器、当前时间、知识库检索
- **框架与模型解耦**：换模型只需改启动参数，无需改动任何框架代码

## 架构

```mermaid
flowchart TB
    U[用户输入] --> CLI[cli.py 入口]
    CLI --> KB[KnowledgeBase<br/>RAG 知识库]
    CLI --> AGENT[AgentLoop<br/>ReAct 循环引擎]

    AGENT -->|"Think 决策<br/>(GBNF 约束)"| LLM[llama-server<br/>/v1/chat/completions]
    KB -->|"文本向量化"| EMB[llama-server<br/>/v1/embeddings]

    AGENT -->|"Act 执行"| TOOLS[工具层 ToolRegistry]
    TOOLS --> CALC[calculator]
    TOOLS --> TIME[current_time]
    TOOLS --> BMI[bmi]
    TOOLS --> DOSE[dose_interval]
    TOOLS --> RETR[retrieve]
    RETR -- "语义检索" --> KB

    TOOLS -->|"Observe 结果回填"| AGENT
    AGENT -->|"final_answer"| U
```

分层说明：

- **Python 层（大脑）**：`AgentLoop` 负责有状态的循环编排——记录对话历史、判断终止条件、反复调用工具。ReAct 的"循环"在这一层实现。
- **推理层（算力）**：llama.cpp 的 `llama-server` 提供无状态的单次推理与 Embedding API，Python 层通过 HTTP 调用。

## 技术栈

| 层 | 技术 |
|----|------|
| 语言 | Python（Agent 循环 / RAG / 工具） |
| 模型 | Qwen2.5-7B-Instruct（GGUF Q4_K_M 量化） |
| 推理后端 | llama.cpp（llama-server，含 `--embeddings --pooling mean`） |
| 输出约束 | GBNF 语法（约束解码） |
| 依赖 | requests |

## 目录结构

```
agent/                       # Agent 实现（Python 层）
├── cli.py                   # 命令行入口
├── engine.py                # ReAct 循环引擎（think / act / run）
├── schema.py                # 数据结构（AgentAction / ToolResult 等）
├── tools.py                 # 工具注册与实现
├── rag.py                   # RAG 检索（切块 / embedding / 余弦相似度 / 缓存）
└── requirements.txt         # 依赖声明
docs/kb/                     # 医疗健康知识库（12 篇 markdown）
grammars/
└── agent-toolcall.gbnf      # GBNF 输出约束语法
README.md                    # 项目说明
ERRLOG.md                    # 开发日志（踩坑记录与认知沉淀）
```

## 快速开始

### 1. 启动 llama-server（本地推理 + Embedding）

`llama-server` 由 [llama.cpp](https://github.com/ggml-org/llama.cpp) 提供，需先自行编译或下载；`-m` 指向本地 GGUF 模型文件。

```powershell
& "path/to/llama-server.exe" `
  -m "path/to/qwen2.5-7b-instruct-q4_k_m.gguf" `
  --port 8080 --embeddings --pooling mean
```

> `--embeddings --pooling mean` 是 RAG 必需：前者开启 Embedding 接口，后者指定向量合并方式。

### 2. 运行 Agent

```powershell
cd agent
pip install -r requirements.txt   # 仅需 requests
python cli.py
```

首次运行会构建向量库（约 60 个文本块，需几分钟），之后由 `.kb_cache.pkl` 缓存秒开。

### 3. 提问示例

| 问题 | 触发工具 |
|------|----------|
| 布洛芬颗粒有什么禁忌？ | `retrieve` |
| 高血压的降压目标是多少？ | `retrieve` |
| 我身高170体重80，算一下bmi | `bmi` |
| 每天吃3次药，间隔多久？ | `dose_interval` |

输入 `/quit` 退出。

## 工作原理

### ReAct 循环（Think → Act → Observe）

1. **Think**：模型基于对话历史决策下一步——调用工具（`tool_call`）或给出最终回答（`final_answer`）。
2. **Act**：若为工具调用，`AgentLoop` 查找并执行对应工具。
3. **Observe**：工具返回结果被回填进对话历史，供下一轮决策参考。
4. 循环直至模型输出 `final_answer` 或达到 `max_steps` 上限。

循环终止的判定权在模型——它输出 `final_answer` 即视为"答完"，引擎立即返回；这是 ReAct 的核心特征，也是其局限之一（见下文）。

### GBNF 语法约束

本地小模型输出不稳定，`grammars/agent-toolcall.gbnf` 在采样阶段强制过滤非法 token，把输出锁定为两种合法 JSON 之一：

```
{"type":"tool_call","tool":"...","input":"..."}
{"type":"final_answer","content":"..."}
```

### RAG 检索

- **离线准备**：文档 → 切块（300 字 / 60 字重叠）→ Embedding 向量化 → 存盘缓存（`.kb_cache.pkl`）
- **在线问答**：问题 → Embedding → 余弦相似度排序 → 取 top-3 片段拼入 prompt → 模型基于片段回答

### 工具系统

| 工具 | 说明 |
|------|------|
| `retrieve` | 检索本地医疗知识库（核心） |
| `bmi` | 计算 BMI（中国成人标准：18.5 / 24 / 28 分级），支持斤/公斤自动换算 |
| `dose_interval` | 按每日服药次数计算服药间隔（24 ÷ 次数） |
| `calculator` | 安全数学计算（白名单字符 + 受限 eval） |
| `current_time` | 获取当前时间 |

工具通过 `ToolRegistry` 统一注册，具备一致的输入/输出契约，可动态扩展。

## 知识库（12 篇）

| 类别 | 文档 |
|------|------|
| 药品说明书 | 艾司奥美拉唑镁、布洛芬颗粒、盐酸头孢卡品酯颗粒、蒙脱石混悬液 |
| 慢性病/疾病指南 | 高血压、脑血管病（卒中）、乳腺癌、糖尿病 |
| 通用健康常识 | 用药常识、慢性病管理、营养、急救 |

资料来源：国家药品监督管理局批准的说明书、国家级/专业学会正式指南、中国红十字会急救规范、《中国居民膳食指南》等权威公开文件。

## 已知局限与演进方向

通过一组对照实验，问题可以分成两个层级：

1. **模型能力边界**（换大模型可治本）：小模型（2B）在单位换算、结果忠实性、工具路由上不稳定，换 Qwen2.5-7B 后基本消除。
2. **架构级局限**（换模型无效，根因在 ReAct 设计）：
   - **工具调用惰性**：对"自认有把握"的常识题，倾向不调工具、凭记忆硬答。
   - **多子任务漏答**：无状态单步决策没有"待办清单"，多子问题会丢三落四。

演进方向：从纯 ReAct 走向 **ReAct + 任务分解（planning）+ 自检（self-reflection）**。详见 [ERRLOG.md](ERRLOG.md)。

## 项目日志

完整的开发过程、踩坑记录与认知沉淀见 [ERRLOG.md](ERRLOG.md)。