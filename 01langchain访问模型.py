from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()
model = ChatOpenAI(model="qwen3-30b-a3b-instruct-2507")

res = model.invoke("介绍一下你自己")
print(res)
