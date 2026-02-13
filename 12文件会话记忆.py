from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import FileChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

# 确保存储目录存在
MEMORY_DIR = "./memory_data"
if not os.path.exists(MEMORY_DIR):
    os.makedirs(MEMORY_DIR)

def get_session_history(session_id: str):
    """
    根据 session_id 获取文件存储的聊天历史。
    文件将被保存在 ./memory_data/{session_id}.json
    """
    file_path = os.path.join(MEMORY_DIR, f"{session_id}.json")
    # ensure_ascii=False 保证中文在json文件中正常显示，而不是转义符
    return FileChatMessageHistory(file_path=file_path, ensure_ascii=False)

# 定义提示模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "你需要根据历史会话回答用户问题"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}"),
])  

# 初始化模型和解析器
model = ChatOpenAI(model="gpt-4o-mini")
parser = StrOutputParser()

#打印提示词的函数加入链中
def print_prompt(prompt):
    print(prompt.to_string())
    return prompt

# 构建带历史记录的链
chain = RunnableWithMessageHistory(
    runnable=prompt | (print_prompt) | model | parser,
    get_session_history=get_session_history,
    input_messages_key="question",
    history_messages_key="chat_history",
)

if __name__ == "__main__":
    # 使用一个固定的 session_id，这样多次运行脚本可以看到“记忆”被持久化了
    session_id = "user_123"
    config = {"configurable": {"session_id": session_id}}

    print(f"当前会话ID: {session_id}")
    print(f"历史记录文件: {os.path.join(MEMORY_DIR, f'{session_id}.json')}")
    
    # # 第一次提问
    # print("\n--- 第一轮对话 ---")
    # response = chain.invoke({"question": "我有一个很大的房子"}, config=config)
    # print(f"AI: {response}")

    # response = chain.invoke({"question": "我住在美国"}, config=config)
    # print(f"AI: {response}")
    # response = chain.invoke({"question": "我喜欢打篮球"}, config=config)
    # print(f"AI: {response}")
    #第二次提问（测试记忆）
    print("\n--- 第二轮对话 ---")
    response = chain.invoke({"question": "总结一下我"}, config=config)
    print(f"AI: {response}")

    print("\n提示：你可以尝试再次运行此脚本，或者查看 memory_data 目录下的 json 文件，验证记忆是否被持久化保存。")
