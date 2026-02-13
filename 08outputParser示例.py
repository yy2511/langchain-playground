from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的唐诗作者"),
    ("human", "{input}"),
])

model = ChatOpenAI(model="gpt-4o-mini")

model2 = ChatOpenAI(model="gpt-4o-mini")

parser = StrOutputParser()

chain = prompt | model2 | parser |model2|parser

print(chain.invoke({"input": "给我写一首唐诗"}))
