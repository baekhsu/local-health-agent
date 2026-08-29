"""ReAct Agent 命令行界面"""
import os

from engine import AgentLoop
from tools import create_default_tools
from schema import AgentConfig
from rag import KnowledgeBase


def main():
    config = AgentConfig()

    # 创建本地知识库（用项目 docs/ 目录里的文档）
    docs_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "docs", "kb",
    )
    kb = None
    cache_file = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        ".kb_cache.pkl",
    )
    try:
        kb = KnowledgeBase(docs_dir, config.server_url, cache_file=cache_file)
    except Exception as e:
        print(f"[RAG] 知识库初始化失败（retrieve 工具将不可用）: {e}")

    tools = create_default_tools(kb=kb)
    agent = AgentLoop(config, tools)

    print("=" * 50)
    print("  本地 RAG Agent - 私有知识库问答")
    print("  基于 llama.cpp 推理引擎")
    print("=" * 50)
    print("\n已加载工具：")
    print(tools.describe())
    print("\n输入问题（输入 /quit 退出）：")

    while True:
        try:
            query = input("\n> ").strip()
            if query.lower() in ("/quit", "/exit", "/q"):
                break
            if not query:
                continue

            result = agent.run(query)
            print(f"\n回答: {result['answer']}")
            print(f"用了 {result['steps']} 步")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"出错: {e}")

    print("\n再见！")


if __name__ == "__main__":
    main()
