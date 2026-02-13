from langchain_core.output_parsers import JsonOutputParser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

strParser = StrOutputParser()
jsonParser = JsonOutputParser()

model = ChatOpenAI(model="gpt-4o")

firstPrompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的唐诗作者,请以json格式输出,json的key为title,content"),
    ("human", "{input}"),
])
secondPrompt = ChatPromptTemplate.from_messages([
    ("system", "请把content中的内容逐句翻译为大白话,并将原文也附上"),
    ("human", "{content}"),
])
chain = firstPrompt | model | jsonParser | secondPrompt | model | strParser
for chunk in chain.stream({"input": "给我写一首唐诗"}):
    if chunk:
        print(chunk, end="", flush=True)