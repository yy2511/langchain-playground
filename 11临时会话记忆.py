# 导入 LangSmith 配置模块（虽然此处未实际使用 configure）
from langsmith import configure
# 导入 LangChain 核心可运行组件：Lambda、并行、透传等（本例中仅用到透传思想）
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
# 导入聊天提示模板，用于构造带变量的提示
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
# 导入字符串输出解析器，将模型输出解析为字符串
from langchain_core.output_parsers import StrOutputParser
# 导入 OpenAI 聊天模型接口
from langchain_openai import ChatOpenAI
# 加载 .env 文件中的环境变量（如 OPENAI_API_KEY）
from dotenv import load_dotenv
# 导入支持历史消息的可运行链封装
from langchain_core.runnables.history import RunnableWithMessageHistory
# 导入内存中的聊天消息历史记录存储
from langchain_community.chat_message_histories import ChatMessageHistory

# 加载环境变量，确保 API 密钥等配置可用
load_dotenv()

# 全局内存存储，用于按 session_id 保存不同用户的对话历史
store = {}

def get_session_history(session_id: str):
    """
    根据 session_id 获取对应的聊天历史记录对象。
    如果该 session 不存在，则新建一个 ChatMessageHistory 实例并缓存。
    """
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

# 定义聊天提示模板：将历史对话记录与用户当前问题拼接成模型输入
prompt = ChatPromptTemplate.from_messages([
    ("system", "你需要根据历史会话回答问题"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}"),
])

def print_prompt(ai_message):
    """
    打印模型返回的消息内容。
    """
    print(ai_message.to_string(),end="\n\n")
    return ai_message
# 初始化 GPT-4o-mini 模型实例
model = ChatOpenAI(model="gpt-4o-mini")

# 初始化字符串输出解析器，用于提取模型返回的文本内容
parser = StrOutputParser()

# 构建带有历史消息管理功能的链：
#  runnable: 核心执行链（提示 -> 模型 -> 解析）
#  get_session_history: 回调函数，用于获取/创建会话历史
#  input_messages_key: 指定用户当前问题在输入字典中的 key
#  history_messages_key: 指定历史消息在提示模板中的变量名
chain = RunnableWithMessageHistory(
    runnable=prompt | print_prompt |model | parser,
    get_session_history=get_session_history,
    input_messages_key="question",
    history_messages_key="chat_history",
)

# 当脚本直接运行时，进行本地测试
if __name__ == "__main__":
    # 固定一个测试会话 ID
    session_id = "123"
    # 构造 config 字典，传入会话 ID 供 RunnableWithMessageHistory 使用
    config ={
        "configurable": {"session_id": session_id}  
    }

    # 第一次调用：告诉模型小明有一只猫
    response = chain.invoke({"question": "小明有一只猫"}, config=config)
    print("第一次执行,ai回复：",response,end="\n\n")

    # 第二次调用：告诉模型小明有两条狗（历史已包含“一只猫”）
    response = chain.invoke({"question": "小明有两条狗"}, config=config)
    print("第二次执行,ai回复：",response,end="\n\n")    

    # 第三次调用：询问小明总共有多少宠物，模型应结合历史回答“3 只”
    response = chain.invoke({"question": "小明有几个宠物？"}, config=config)
    print("第三次执行,ai回复：",response,end="\n\n")    
