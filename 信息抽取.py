import os
from openai import OpenAI

from dotenv import load_dotenv
import json
load_dotenv()
# 配置你的 API Key 和 Base URL（请替换为你的实际值）
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),      # 从环境变量读取
    base_url=os.getenv("OPENAI_BASE_URL")
)
# 定义 schema 字段
schema = ['日期', '股票名称', '开盘价', '收盘价', '成交量']

# 示例数据（Few-Shot）
examples_data = [
    {
        "content": "2023-01-10，股市震荡。股票强大科技A股今日开盘价100人民币，一度飙升至105人民币，随后回落至98人民币，最终以102人民币收盘，成交量达到520000。",
        "answers": {
            "日期": "2023-01-10",
            "股票名称": "强大科技A股",
            "开盘价": "100人民币",
            "收盘价": "102人民币",
            "成交量": "520000"
        }
    },
    {
        "content": "2024-05-16，股市利好。股票英伟达美股今日开盘价105美元，一度飙升至109美元，随后回落至100美元，最终以116美元收盘，成交量达到3560000。",
        "answers": {
            "日期": "2024-05-16",
            "股票名称": "英伟达美股",
            "开盘价": "105美元",
            "收盘价": "116美元",
            "成交量": "3560000"
        }
    }
]
# 待抽取的问题列表
questions = [
    "2025-06-16，股市利好。股票传智教育A股今日开盘价66人民币，一度飙升至70人民币，随后回落至65人民币，最终以68人民币收盘，成交量达到123000。",
    "2025-06-06，股市利好。股票黑马程序员A股今日开盘价200人民币，一度飙升至211人民币，随后回落至201人民币，最终以206人民币收盘。"
]

# 构建消息列表
messages = [
    {"role": "system", "content": "你是金融专家，需要从文本中提取指定字段：['日期', '股票名称', '开盘价', '收盘价', '成交量']，请严格按照 JSON 格式输出结果。如果某字段未提及，请留空或写'未知'。"}
]

# 添加 Few-Shot 示例
for example in examples_data:
    messages.append({"role": "user", "content": example["content"]})
    messages.append({"role": "assistant", "content": json.dumps(example["answers"],ensure_ascii=False)})  # 注意：这里用字符串形式模拟 JSON 输出

#print(messages)
# 提问并获取结果
for q in questions:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages + [{"role": "user", "content": f"请按照示例，从以下文本中提取信息：{q}"}]
    )
    print(f"输入文本: {q}")
    print(f"提取结果: {response.choices[0].message.content}")
    #print(response.choices[0].message.content)
    print(f"提取结果字典格式：{json.loads(response.choices[0].message.content)}\n\n")
    #result = json.loads(response.choices[0].message.content)
    #print("解析后的字典:", result)