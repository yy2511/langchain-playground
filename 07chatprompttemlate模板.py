from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

# 历史消息
history = [
    # ("system", "你是一个专业的唐诗作者"),
    ("human", "你好"),
    ("ai", "我可以回答任何问题"),
]

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的唐诗作者"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

result = chat_prompt.invoke({"history": history, "input": "请写一个边塞风格的诗"})
print(result)
print(result.to_string())

model = ChatOpenAI(model="gpt-4o-mini")

chain = chat_prompt | model

try:
    for chunk in chain.stream({"history": history, "input": "请写一个边塞风格的诗"}):
        if chunk.content:
            print(chunk.content, end="", flush=True)
except Exception as e:
    print(f"发生错误: {e}")
