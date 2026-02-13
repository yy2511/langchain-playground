# 调用提示词模板
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompts import PromptTemplate
load_dotenv()

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的唐诗作者"),
    ("human", "{input}"),
])

# 调用提示词模板
prompt_from_messages = prompt.format(input="给我写一首唐诗")
print(f"从消息格式格式化后的提示词: {prompt_from_messages}")

prompt_template = PromptTemplate.from_template(
    "你是一个专业的{subject}作者，{input}"
)



#创建模型
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-4o-mini")

#生成链
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

chain = (
    {"subject": RunnablePassthrough(), "input": RunnablePassthrough()}
    | prompt_template
    | model
    | StrOutputParser()
)

# 调用链
result = chain.invoke({"subject": "散文", "input": "给我写一段散文"})
print(f"链调用结果: {result}")

