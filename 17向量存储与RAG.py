# 学习向量存储 (VectorStore) 与 RAG (检索增强生成)
#
# 本示例演示完整的 RAG 流程：
# 1. 加载文档 (Loader)
# 2. 文档分割 (Splitter)
# 3. 向量化 (Embedding)
# 4. 存储到向量数据库 (VectorStore - Chroma)
# 5. 检索 (Retrieval)
# 6. 生成回答 (Generation)

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

# 0. 准备测试数据
# 如果 data/example.txt 不存在，我们先创建一个
file_path = "data/rag_example.txt"
if not os.path.exists("data"):
    os.makedirs("data")

# 写入一些关于 LangChain 的知识，供 RAG 检索
with open(file_path, "w", encoding="utf-8") as f:
    f.write("""
LangChain 是一个用于构建基于大语言模型 (LLM) 的应用程序的框架。
它的核心概念包括：
1. Components (组件)：用于处理语言模型的构建块，如 Prompt Templates, Models, Output Parsers。
2. Chains (链)：将多个组件组合在一起以完成特定任务。
3. Agents (智能体)：让模型根据目标自主决定调用哪些工具。
4. Memory (记忆)：在对话中保持状态。
5. Retrieval (检索)：从外部数据源获取相关信息并提供给模型。

关于 VectorStore (向量存储)：
向量存储负责存储嵌入向量 (Embeddings) 并提供向量检索功能。
常见的向量数据库有 Chroma, FAISS, Pinecone, Milvus 等。
在 LangChain 中，我们通常使用 Embeddings 类（如 OpenAIEmbeddings）将文本转换为向量。
""")

print(f"--- 1. 加载文档: {file_path} ---")
loader = TextLoader(file_path, encoding="utf-8")
docs = loader.load()
print(f"原始文档长度: {len(docs[0].page_content)} 字符")


print("\n--- 2. 文档分割 ---")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,    # 每个块的大小
    chunk_overlap=50   # 重叠部分，防止语义在切分处丢失
)
splits = text_splitter.split_documents(docs)
print(f"分割成 {len(splits)} 个文档块 (Chunks)")
# 打印一下分割后的内容预览
for i, split in enumerate(splits):
    print(f"  Chunk {i+1}: {split.page_content[:30]}...")


print("\n--- 3. 初始化向量数据库 (Chroma) ---")
# 使用 OpenAI 的 Embedding 模型
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# 创建 Chroma 向量库
# from_documents 会自动调用 embeddings 将 splits 转换成向量并存入 Chroma
# collection_name 是数据库中的集合名称
vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embeddings,
    collection_name="langchain_tutorial",
    persist_directory="./chroma_db" # 如果需要持久化保存到磁盘，可以指定目录
)
print("向量库构建完成！")


print("\n--- 4. 创建检索器 (Retriever) ---")
# 检索器是 RAG 的核心组件，它负责根据用户的 Query 找到最相关的文档块
# search_kwargs={"k": 2} 表示只返回最相关的 2 个块
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 2})

# 测试一下检索效果
query = "LangChain 的核心概念有哪些？"
retrieved_docs = retriever.invoke(query)
print(f"针对问题 '{query}' 检索到的相关文档:")
for doc in retrieved_docs:
    print(f"- {doc.page_content}...")


print("\n--- 5. 构建 RAG 链 (Retrieval-Augmented Generation) ---")
# RAG 的标准流程：
# Query -> Retriever -> Relevant Docs -> Combine -> LLM -> Answer

llm = ChatOpenAI(model="gpt-4o-mini")

# 定义 Prompt 模板
template = """你是一个问答助手。请根据下面的上下文 (Context) 回答用户的问题。
如果上下文中没有答案，请直接说“我不知道”，不要编造。

上下文:
{context}

问题:
{question}
"""
prompt = ChatPromptTemplate.from_template(template)

def format_docs(docs):
    """将检索到的多个文档块拼接成一个字符串"""
    return "\n\n".join(doc.page_content for doc in docs)

def debug_docs(docs):
    """打印检索到的文档用于调试"""
    print(f"\n[DEBUG] 检索到 {len(docs)} 个文档块:")
    for i, doc in enumerate(docs):
        print(f"--- Doc {i+1} ---")
        print(doc.page_content)
    return docs

# 构建 LCEL 链
rag_chain = (
    {"context": retriever | debug_docs | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print("\n--- 6. 执行 RAG 问答 ---")
questions = [
    "LangChain 的核心概念有哪些？",
    "什么是 VectorStore？",
    "今天天气怎么样？" # 这个问题在文档中没有答案，测试模型的边界
]

for q in questions:
    print(f"\n用户提问: {q}")
    response = rag_chain.invoke(q)
    print(f"AI 回答: {response}")

# 清理：实际项目中可能不需要，但在练习中为了避免重复添加数据，可以在最后清理掉
# vectorstore.delete_collection()

