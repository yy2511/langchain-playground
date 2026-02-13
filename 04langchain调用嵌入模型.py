# 调用嵌入模型
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()
embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")

# 调用嵌入模型
embedding = embeddings.embed_query("你好")
print(embedding)

#批量调用
embeddings = embeddings.embed_documents(["你好", "你好，我是一个诗人"])
print(embeddings)
