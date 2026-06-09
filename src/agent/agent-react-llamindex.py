from llama_index.core import SimpleDirectoryReader, Settings, StorageContext
from llama_index.core import VectorStoreIndex, load_index_from_storage
from llama_index.embeddings.dashscope import DashScopeEmbedding, DashScopeTextEmbeddingModels
from llama_index.core.tools import QueryEngineTool
from llama_index.core.agent import ReActAgent
import asyncio
from dotenv import load_dotenv

# 假设你的自定义 LLM 在此路径
from agent.my_llm import deepseek_llm

load_dotenv()

# ── 配置大模型 ──────────────────────────────────────────────
Settings.llm = deepseek_llm
Settings.embed_model = DashScopeEmbedding(
    model_name=DashScopeTextEmbeddingModels.TEXT_EMBEDDING_V2,
)

# ── 加载/创建索引 ────────────────────────────────────────────
def load_or_build_index(pdf_path: str, persist_dir: str) -> VectorStoreIndex:
    """优先从本地加载索引，不存在则从 PDF 重新构建并持久化。"""
    try:
        storage_context = StorageContext.from_persist_dir(persist_dir)
        index = load_index_from_storage(storage_context)
        print(f"✅ 从本地加载索引：{persist_dir}")
    except Exception:
        print(f"⚠️  本地索引不存在，重新构建：{persist_dir}")
        docs = SimpleDirectoryReader(input_files=[pdf_path]).load_data()
        index = VectorStoreIndex.from_documents(docs)
        index.storage_context.persist(persist_dir=persist_dir)
    return index

A_index = load_or_build_index("../doc/A.pdf", "./A_index")
B_index = load_or_build_index("../doc/B.pdf", "./B_index")

# ── 创建查询引擎 ─────────────────────────────────────────────
# similarity_top_k=3 对于单页 PDF 足够；中文财报建议保持中文查询
A_engine = A_index.as_query_engine(similarity_top_k=3)
B_engine = B_index.as_query_engine(similarity_top_k=3)

# ── 工具描述要足够具体，让 Agent 知道该用哪个工具 ────────────
query_engine_tools = [
    QueryEngineTool.from_defaults(
        query_engine=A_engine,
        name="A_Finance",
        description=(
            "查询宝尊电商有限公司（BZUN，纳斯达克）2025年第三季度财报数据，"
            "包括营收、利润、运营亏损、各业务板块收入及管理层讨论等信息。"
        ),
    ),
    QueryEngineTool.from_defaults(
        query_engine=B_engine,
        name="B_Finance",
        description=(
            "查询跨境通宝电子商务股份有限公司（002640，深交所）2025年第三季度财报数据，"
            "包括营收、净利润、现金流、资产负债表变动及特别事项等信息。"
        ),
    ),
]

# ── 构建 Agent ───────────────────────────────────────────────
agent = ReActAgent(
    tools=query_engine_tools,
    llm=Settings.llm,
    verbose=True,
    system_prompt=(
        "你是一位专业的财务分析师。"
        "在调用查询工具时，请务必使用中文关键词进行检索，"
        "例如'净利润'、'营收'、'运营亏损'等，以确保向量检索准确命中财报内容。"
        "分析完成后，用中文输出结构化的对比报告。"
    ),
)

async def main():
    question = (
        "请分别查询宝尊电商（A公司）和跨境通宝（B公司）的2025年第三季度总净营收情况，"
        "并对比分析两家公司的盈利能力差异。"
    )
    response = await agent.run(question)
    print("\n" + "="*60)
    print("📊 分析结果：")
    print("="*60)
    print(response)

if __name__ == "__main__":
    asyncio.run(main())