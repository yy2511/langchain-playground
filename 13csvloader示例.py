# 学习 CSVLoader
# CSVLoader 是 LangChain 中最基础的文档加载器之一，用于从 CSV 文件中加载数据为 Document 对象。
# 每个 Document 对象通常代表 CSV 中的一行。

from langchain_community.document_loaders import CSVLoader
import os

# 示例文件路径
file_path = "data/example.csv"

# 1. 基本用法：加载整个 CSV 文件
print("\n--- 1. 基本加载 ---")
loader = CSVLoader(file_path=file_path)
data = loader.load()

# 打印加载的前两条数据
for doc in data[:2]:
    print(f"内容(page_content): {doc.page_content}")
    print(f"元数据(metadata): {doc.metadata}")
    print("-" * 20)


# 2. 自定义 CSV 解析参数 (csv_args)
# 有时候 CSV 文件可能使用了不同的分隔符、引号字符或字段名。
# 我们可以通过 csv_args 参数传递给底层的 Python csv 模块。
print("\n--- 2. 自定义 CSV 解析参数 ---")
# 假设我们要自定义一些解析行为，例如指定字段名（虽然这里示例文件已有表头，仅作演示）
loader_custom = CSVLoader(
    file_path=file_path,
    csv_args={
        "delimiter": ",",
        "quotechar": '"',
        # "fieldnames": ["Emp", "Dept", "Sal", "Comm"] # 如果文件没有表头可以使用这个
    }
)
data_custom = loader_custom.load()
print(f"自定义加载的数据条数: {len(data_custom)}")


# 3. 指定 source_column (来源列)
# 默认情况下，metadata 中的 source 是文件路径。
# 有时我们需要让 source 指向 CSV 中的某一列（例如 ID 列或 URL 列），以便在检索时能追溯到具体来源。
print("\n--- 3. 指定 source_column ---")
loader_source = CSVLoader(file_path=file_path, source_column="Employee")
data_source = loader_source.load()

for doc in data_source[:2]:
    # 注意看 metadata 中的 source 变成了 Employee 列的值
    print(f"元数据(metadata): {doc.metadata}")


# 4. 结合 UnstructuredCSVLoader (高级用法)
# 如果需要更高级的解析功能（如处理非结构化布局），可以使用 UnstructuredCSVLoader
# 需要安装 unstructured 库: pip install unstructured
try:
    from langchain_community.document_loaders import UnstructuredCSVLoader
    print("\n--- 4. UnstructuredCSVLoader (高级) ---")
    loader_unstructured = UnstructuredCSVLoader(file_path=file_path, mode="elements")
    docs_unstructured = loader_unstructured.load()
    print(f"Unstructured 加载的第一条: {docs_unstructured[0].page_content[:50]}...")
except ImportError:
    print("\n--- 4. UnstructuredCSVLoader (跳过) ---")
    print("未安装 unstructured 库，跳过此演示。")
except Exception as e:
    print(f"\n--- 4. UnstructuredCSVLoader (出错) ---")
    print(f"加载出错: {e}")
