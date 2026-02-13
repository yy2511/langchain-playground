# 学习 JSONLoader
# JSONLoader 用于加载 JSON 文件。它的核心功能依赖于 jq 库，
# 允许你使用 jq schema 来精确提取 JSON 中的特定字段作为 Document 的内容。
#
# 依赖: 需要安装 jq 库
# pip install jq

from langchain_community.document_loaders import JSONLoader
from pathlib import Path
import json

file_path = "data/example.json"

# 1. 基本用法：提取特定字段 (jq_schema)
# 假设我们只想提取所有员工的 "bio" (简介) 作为文档内容
print("\n--- 1. 基本加载 (提取 bio) ---")
try:
    # jq_schema='.employees[].bio' 表示：
    # 1. 访问根对象的 employees 数组
    # 2. 遍历数组中的每个元素 ([])
    # 3. 取出每个元素的 bio 字段
    loader = JSONLoader(
        file_path=file_path,
        jq_schema='.employees[].bio',
        text_content=False # 如果提取的是字符串，设为 False（默认）；如果是对象需转字符串，设为 True(但通常 text_content=False 表示提取的值直接作为 page_content)
                           # 更正：text_content=False (默认) 表示提取的值不仅限于字符串，可以是任何 JSON 类型，loader 会自动转字符串。
                           # 但在最新版中，如果 jq_schema 提取的是字符串，通常不需要额外配置。
    )
    data = loader.load()
    for doc in data:
        print(f"内容: {doc.page_content}")
        print(f"元数据: {doc.metadata}")
        print("-" * 20)
except Exception as e:
    print(f"加载失败 (可能未安装 jq): {e}")


# 2. 提取整个对象 (content_key)
# 有时我们想把整个员工对象作为文档内容，或者提取多个字段
print("\n--- 2. 提取复杂对象 ---")
try:
    # 提取整个 employees 数组中的每个对象
    # text_content=False: 表示提取的结果不一定是纯文本，loader 会将其 json.dumps 后作为 page_content
    loader_obj = JSONLoader(
        file_path=file_path,
        jq_schema='.employees[]',
        text_content=False
    )
    data_obj = loader_obj.load()
    print(f"提取了 {len(data_obj)} 个文档")
    print(f"第一个文档内容: {data_obj[0].page_content}")
except Exception as e:
    print(f"加载失败: {e}")


# 3. 提取元数据 (metadata_func)
# JSONLoader 最强大的功能之一是可以在提取内容的同时，提取额外的元数据（如员工姓名、ID）
print("\n--- 3. 提取内容并附带元数据 ---")

# 定义一个函数，输入是 jq 提取出的每一条记录（dict），以及当前的 metadata（dict）
def metadata_func(record: dict, metadata: dict) -> dict:
    metadata["employee_id"] = record.get("id")
    metadata["name"] = record.get("name")
    metadata["department"] = record.get("department")
    # source 默认是文件路径，我们可以覆盖它，或者保留
    return metadata

try:
    loader_metadata = JSONLoader(
        file_path=file_path,
        jq_schema='.employees[]',      # 提取每个员工对象
        content_key="bio",             # 从对象中提取 "bio" 字段作为 page_content
        metadata_func=metadata_func    # 使用上面的函数提取额外的 metadata
    )
    
    data_metadata = loader_metadata.load()
    for doc in data_metadata:
        print(f"内容: {doc.page_content}")
        print(f"元数据: {doc.metadata}")
        print("-" * 20)
except Exception as e:
    print(f"加载失败: {e}")


# 4. JSON Lines (JSONL) 支持
# 如果文件是 JSON Lines 格式（每行一个完整的 JSON 对象），只需设置 json_lines=True
# 这里仅作代码演示，不实际运行（因为 example.json 不是 JSONL 格式）
# loader = JSONLoader(file_path="data/example.jsonl", jq_schema='.', json_lines=True)
