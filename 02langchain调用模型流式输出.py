from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()
model = ChatOpenAI(model="gpt-4o-mini")
#流式输出
res = model.stream("什么是深度学习")
for chunk in res:
    if chunk.content:
        print(chunk.content, end="", flush=True)
