#学习few-shot提示词模板
from itertools import chain
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
    MessagesPlaceholder,
    PromptTemplate
)
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini")

# 定义示例：教模型如何把现代口语翻译成“文言文”风格
examples = [
    {"old": "你好吗？", "now": "安否？"},
    {"old": "不仅长得帅，还很有才华。", "now": "非唯貌若潘安，亦且才比子建。"},
    {"old": "我要去睡觉了。", "now": "吾将以此身寄于黑夜。"},
]
# 定义示例模板 (注意：Chat模式下建议直接用 from_messages)
example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{old}"),
    ("ai", "{now}"),
])

# few-shot 聊天提示词模板 (不使用 prefix/suffix)
few_shot_prompt = FewShotChatMessagePromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
)

#   使用 ChatPromptTemplate 组合：System(前缀) + FewShot(中间示例) + Human(后缀/新输入)
final_prompt = ChatPromptTemplate.from_messages([
    ("system", "请把以下现代口语翻译成“文言文”风格:"),
    few_shot_prompt,
    ("human", "{input}"),
])

# 调用提示词模板
result = final_prompt.invoke({"input": "你好吗？"})

print(f"从模板格式化后的提示词: {result.to_string()}")

chain = final_prompt | model 

res = chain.invoke({"input": "你在干嘛？"})
print(res.content)
