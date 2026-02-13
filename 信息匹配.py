import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL")
)

# 文本匹配任务：判断两个句子是否表达相同或相似的意思
# Few-Shot 示例（与文档一致）
examples = [
    {
        "user": "句子一：公司ABC发布了季度财报,显示盈利增长。\n句子二：财报披露,公司ABC利润上升",
        "bot": "存在关联"
    },
    {
        "user": "句子一：黄金价格下跌,投资者抛售。\n句子二：外汇市场交易额创下新高",
        "bot": "不存在关联"
    }
]

# 待匹配的句子对
sentence_pairs = [
    ("公司ABC发布了季度财报,显示盈利增长。", "财报披露,公司ABC利润上升"),
    ("黄金价格下跌,投资者抛售。", "外汇市场交易额创下新高"),
    ("今日大盘上涨。", "今天股市收红。"),
]

messages = [
    {
        "role": "system",
        "content": "你正在做「文本匹配任务」：根据用户给出的两个句子，判断它们是否表达相同或相似的意思。"
    }
]

for ex in examples:
    messages.append({"role": "user", "content": ex["user"]})
    messages.append({"role": "assistant", "content": ex["bot"]})

for s1, s2 in sentence_pairs:
    user_content = f"句子一：{s1}\n句子二：{s2}，根据上面的例子输出"
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages + [{"role": "user", "content": user_content}]
    )
    result = response.choices[0].message.content.strip()
    print(f"句子一: {s1}")
    print(f"句子二: {s2}")
    print(f"匹配结果: {result}\n")