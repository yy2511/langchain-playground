from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage


load_dotenv()
model = ChatOpenAI(model="gpt-4o-mini")

# 定义一个消息列表
# messages = [
#     HumanMessage(content="你好"),
#     AIMessage(content="我可以回答任何问题"),
#     HumanMessage(content="给我写一首唐诗"),
#     SystemMessage(content="你是一个边塞诗人"),
# ]
messages = [
    ("human", "你好"),
    ("ai", "我可以回答任何问题"),
    ("human", "给我写一首唐诗"),
    ("system", "你是一个边塞诗人"),
]
#流式输出
res = model.stream(input = messages)
for chunk in res:
    if chunk.content:
        print(chunk.content, end="", flush=True)
