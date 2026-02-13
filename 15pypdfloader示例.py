# 学习 PyPDFLoader
# PyPDFLoader 是 LangChain 中用于加载 PDF 文档的加载器。
# 它使用 pypdf 库来读取 PDF 文件，并将每一页转换为一个 Document 对象。
#
# 依赖: 需要安装 pypdf 库
# pip install pypdf

from langchain_community.document_loaders import PyPDFLoader
import os
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter

# 准备测试数据
file_path = "data/example.pdf"

def create_dummy_pdf(path):
    """如果文件不存在，使用 reportlab 创建一个简单的测试 PDF"""
    if not os.path.exists(path):
        print(f"正在生成测试 PDF 文件: {path}...")
        c = canvas.Canvas(path, pagesize=letter)
        width, height = letter
        
        # 第一页
        c.drawString(100, height - 100, "Hello, LangChain!")
        c.drawString(100, height - 120, "This is the first page of our PDF loader example.")
        c.drawString(100, height - 140, "PyPDFLoader will extract this text.")
        c.showPage()
        
        # 第二页
        c.drawString(100, height - 100, "Page 2")
        c.drawString(100, height - 120, "Here is some more content on the second page.")
        c.drawString(100, height - 140, "End of the document.")
        c.showPage()
        
        c.save()
        print("PDF 生成完毕。")

# 确保 data 目录存在
if not os.path.exists("data"):
    os.makedirs("data")

# 创建 PDF
create_dummy_pdf(file_path)

print("\n--- 1. 基本加载 ---")
try:
    loader = PyPDFLoader(file_path)
    pages = loader.load()

    print(f"加载了 {len(pages)} 页文档")
    for i, page in enumerate(pages):
        print(f"\n[第 {i+1} 页] 元数据: {page.metadata}")
        print(f"内容预览: {page.page_content.strip()}")
        print("-" * 20)

except Exception as e:
    print(f"加载失败: {e}")


print("\n--- 2. 分页加载与合并 ---")
# PyPDFLoader 默认就是按页加载的，所以 load() 返回的就是一个列表，每个元素代表一页。
# 如果你想把所有页的内容合并成一个长文档，可以手动处理：
full_text = "\n\n".join([page.page_content for page in pages])
print(f"合并后的文档长度: {len(full_text)} 字符")
print(full_text)


print("\n--- 3. 提取图像 (extract_images) ---")
# PyPDFLoader (基于 pypdf) 主要关注文本提取。
# 如果需要提取图像，通常需要使用其他加载器如 PDFPlumberLoader 或 UnstructuredPDFLoader。
# 这里仅作说明，PyPDFLoader 不直接支持图像提取作为 Document 内容（虽然 pypdf 库本身有能力提取图片）。
print("PyPDFLoader 主要用于提取文本。如需提取图像或处理复杂布局，建议尝试 UnstructuredPDFLoader。")

