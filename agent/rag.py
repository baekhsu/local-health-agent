"""RAG 检索模块：把本地文档变成可语义检索的知识库"""
import os
import pickle
import requests


class KnowledgeBase:
    """本地知识库

    核心流程分两阶段：
    【离线准备】文档 -> 切块 -> embedding -> 存成向量库（在 __init__ 里完成）
    【在线检索】问题 -> embedding -> 算余弦相似度 -> 返回最相似的块（search 方法）
    """

    def __init__(self, docs_dir, server_url="http://localhost:8080",
                 chunk_size=300, overlap=60, top_k=3, cache_file=None):
        self.docs_dir = docs_dir
        self.server_url = server_url
        self.chunk_size = chunk_size   # 每个文本块的最大字符数
        self.overlap = overlap          # 相邻块之间重叠的字符数
        self.top_k = top_k              # 检索时返回最相似的几个块
        self.cache_file = cache_file    # 向量库缓存文件路径（存盘用，避免重复构建）
        self.chunks = []                # 存储 [(文本, 向量), ...]
        # 有缓存就直接加载，没有就构建并缓存
        if cache_file and os.path.exists(cache_file):
            self._load_cache()
        else:
            self._build()
            if cache_file:
                self._save_cache()

    # ---------- 阶段 1：离线准备 ----------

    def _load_docs(self):
        """递归读取 docs_dir 下所有 .md 和 .txt 文件的内容"""
        docs = []
        if not os.path.isdir(self.docs_dir):
            print(f"[RAG] 目录不存在：{self.docs_dir}")
            return docs
        for root, _dirs, files in os.walk(self.docs_dir):
            for fname in sorted(files):
                if fname.endswith((".md", ".txt")):
                    path = os.path.join(root, fname)
                    try:
                        with open(path, "r", encoding="utf-8") as f:
                            docs.append(f.read())
                    except Exception as e:
                        print(f"[RAG] 读取失败 {path}: {e}")
        return docs

    def _chunk(self, text):
        """把长文本切成固定大小的小块，块与块之间重叠，保持上下文连贯"""
        text = text.strip()
        if len(text) <= self.chunk_size:
            return [text] if text else []
        chunks = []
        start = 0
        while start < len(text):
            chunks.append(text[start:start + self.chunk_size])
            start += self.chunk_size - self.overlap
        return chunks

    def _embed(self, text):
        """调用 llama.cpp 的 /v1/embeddings 接口，把文本转成向量"""
        resp = requests.post(
            f"{self.server_url}/v1/embeddings",
            json={"input": text},
            timeout=120,
        )
        data = resp.json()
        return data["data"][0]["embedding"]

    @staticmethod
    def _cosine_similarity(a, b):
        """计算两个向量的余弦相似度，范围 [-1, 1]，越大越相似"""
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def _build(self):
        """离线准备：加载文档 -> 切块 -> 逐块向量化"""
        docs = self._load_docs()
        if not docs:
            print("[RAG] 警告：没有找到任何文档，retrieve 工具将不可用")
            return
        for doc in docs:
            for chunk in self._chunk(doc):
                try:
                    vec = self._embed(chunk)
                    self.chunks.append((chunk, vec))
                except Exception as e:
                    print(f"[RAG] embedding 失败（确认 llama-server 已启动）: {e}")
                    return
                if len(self.chunks) % 20 == 0:
                    print(f"[RAG] 已处理 {len(self.chunks)} 个文本块...")
        print(f"[RAG] 知识库构建完成，共 {len(self.chunks)} 个文本块")

    # ---------- 缓存 ----------

    def _save_cache(self):
        """把构建好的向量库存到磁盘，下次启动直接加载"""
        with open(self.cache_file, "wb") as f:
            pickle.dump(self.chunks, f)
        print(f"[RAG] 向量库已缓存到 {self.cache_file}")

    def _load_cache(self):
        """从磁盘加载向量库，避免重复构建"""
        with open(self.cache_file, "rb") as f:
            self.chunks = pickle.load(f)
        print(f"[RAG] 从缓存加载知识库，共 {len(self.chunks)} 个文本块（无需重新构建）")

    # ---------- 阶段 2：在线检索 ----------

    def search(self, query):
        """把问题转成向量，找出最相似的 top_k 个文本块并拼接返回"""
        if not self.chunks:
            return "知识库为空，请先在 docs 目录放入文档后重新启动"
        q_vec = self._embed(query)
        scored = sorted(
            ((self._cosine_similarity(q_vec, vec), text) for text, vec in self.chunks),
            key=lambda x: x[0],
            reverse=True,
        )
        top = scored[:self.top_k]
        parts = []
        for i, (score, text) in enumerate(top, 1):
            parts.append(f"[片段{i} | 相似度 {score:.3f}]\n{text}")
        return "\n\n".join(parts)
