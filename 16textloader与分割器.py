# 学习 TextLoader 和 Document Splitters (文档分割器)
#
# TextLoader: 简单的纯文本加载器，将整个文件作为一个 Document 加载。
# Text Splitters: 将长文档分割成小块 (Chunks) 的工具，这对于 RAG（检索增强生成）至关重要。

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)
import os

# 1. 使用 TextLoader 加载文本
print("\n--- 1. TextLoader 加载 ---")
file_path = "data/example.txt"
# 确保文件存在
if not os.path.exists(file_path):
    print(f"文件 {file_path} 不存在，请先创建。")
    exit(1)

loader = TextLoader(file_path, encoding="utf-8")
docs = loader.load()

# TextLoader 默认将整个文件作为一个文档加载
print(f"加载的文档数量: {len(docs)}")
full_text = docs[0].page_content
print(f"文档总长度: {len(full_text)} 字符")
print("-" * 30)


# 2. CharacterTextSplitter (字符分割器)
# 最简单的分割器，基于指定的分隔符（separator）进行分割。
print("\n--- 2. CharacterTextSplitter (简单字符分割) ---")
# chunk_size: 每个块的最大字符数
# chunk_overlap: 相邻块之间的重叠字符数（保持上下文连贯性）
# separator: 分割依据，默认是 "\n\n"
char_splitter = CharacterTextSplitter(
    separator="\n",     # 这里为了演示效果，使用换行符分割
    chunk_size=100,     # 每个块尽量控制在 100 字符以内
    chunk_overlap=20,   # 重叠 20 字符
    length_function=len # 计算长度的函数
)

char_docs = char_splitter.split_documents(docs)
print(f"分割后的文档数量: {len(char_docs)}")
for i, doc in enumerate(char_docs[:3]): # 仅打印前3个块
    print(f"[块 {i+1}] (长度: {len(doc.page_content)})")
    print(doc.page_content.replace("\n", "\\n")) # 替换换行符以便在一行显示
    print("-" * 20)


# 3. RecursiveCharacterTextSplitter (递归字符分割器) - 推荐
# 这是最常用的分割器。它会尝试按顺序使用不同的分隔符列表进行分割，
# 默认分隔符顺序是 ["\n\n", "\n", " ", ""]。
# 它的目标是尽量保持语义的完整性（例如不把一个段落拆得支离破碎，除非段落本身太长）。
print("\n--- 3. RecursiveCharacterTextSplitter (递归分割 - 推荐) ---")

recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20,
    separators=["\n\n", "\n", " ", ""] # 显式指定分隔符列表（虽然这是默认值）
)

rec_docs = recursive_splitter.split_documents(docs)
print(f"分割后的文档数量: {len(rec_docs)}")

for i, doc in enumerate(rec_docs):
    print(f"[块 {i+1}] (长度: {len(doc.page_content)})")
    # 打印前50个字符预览
    preview = doc.page_content.replace("\n", " ")
    if len(preview) > 50:
        preview = preview[:50] + "..."
    print(f"内容: {preview}")
    print("-" * 20)

# 4. 为什么递归分割更好？
# 观察上面的输出，你会发现 RecursiveCharacterTextSplitter 会优先保持段落的完整性。
# 只有当一个段落（由 \n\n 分隔）超过 chunk_size 时，它才会退而求其次，尝试用 \n 分割，
# 再不行才用空格分割。
# 而 CharacterTextSplitter 只是简单粗暴地按固定字符切分，容易切断语义。
