from langchain_core.output_parsers import JsonOutputParser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableLambda
from dotenv import load_dotenv

load_dotenv()

strParser = StrOutputParser()
jsonParser = JsonOutputParser()

model = ChatOpenAI(model="gpt-4o-mini")

firstPrompt = ChatPromptTemplate.from_template(
    "我的邻居姓{last_name},刚生了一个小孩儿，性别是{gender}，\
    起一个名字，只告诉我名字不包含其他信息"
)
myFunc = RunnableLambda(lambda ai_output: {"name": ai_output.content})
secondPrompt = ChatPromptTemplate.from_template(
    "请把{name},解析一下这个名字的含义"
)

chain = firstPrompt | model | myFunc | secondPrompt | model | strParser
#chain = firstPrompt | model | (lambda ai_output: ai_output.content) | secondPrompt | model | strParser
print(chain.invoke({"last_name": "杨", "gender": "男"}))
